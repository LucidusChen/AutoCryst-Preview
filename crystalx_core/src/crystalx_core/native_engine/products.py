"""Signed difference maps and exports of one immutable native scientific result."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import cmath
import gzip
import hashlib
import io
import json
import math
from pathlib import Path

from .model import Model, NativeInputError, write_model
from .numerics import FitMetrics

@dataclass(frozen=True)
class CalculatedObservation:
    h: int
    k: int
    l: int
    intensity: float
    sigma: float
    fc_real: float
    fc_imag: float
    weight: float

@dataclass(frozen=True)
class NativeResult:
    model: Model
    hall: str
    symmetry_operations: tuple[str, ...]
    physical_occupancies: tuple[float, ...]
    multiplicities: tuple[int, ...]
    observations: tuple[CalculatedObservation, ...]
    metrics: FitMetrics
    weight_scale: float
    input_model_sha256: str
    input_hkl_sha256: str

    def canonical_json(self):
        return json.dumps(asdict(self),allow_nan=False,sort_keys=True,separators=(",",":"))

    def sha256(self):
        return hashlib.sha256(self.canonical_json().encode()).hexdigest()


def freeze_result(model, hkl, xs, fc, fit):
    rows = tuple(CalculatedObservation(row.h,row.k,row.l,row.intensity,row.sigma,
                                      float(value.real),float(value.imag),float(w['weight']))
                 for row,value,w in zip(hkl.rows,fc.data(),fit['reflection_values']))
    return NativeResult(model,xs.space_group_info().type().hall_symbol(),
                        tuple(op.as_xyz() for op in xs.space_group()),
                        tuple(sc.occupancy for sc in xs.scatterers()),
                        tuple(sc.multiplicity() for sc in xs.scatterers()), rows,
                        FitMetrics(**fit['metrics']),fit['weighting']['intensity_scale_used_for_weights'],
                        model.source_sha256,hkl.source_sha256)


def difference_density(result: NativeResult, peak_count: int):
    from cctbx import crystal,miller,sgtbx,maptbx
    from cctbx.array_family import flex
    if isinstance(peak_count,bool) or not isinstance(peak_count,int) or not 1<=peak_count<=999:
        raise NativeInputError("native_invalid_map_peak_count")
    symmetry=crystal.symmetry(unit_cell=result.model.cell,
                              space_group_info=sgtbx.space_group_info(symbol="Hall: "+result.hall))
    data=[]
    for row in result.observations:
        fc=complex(row.fc_real,row.fc_imag);modulus=abs(fc)
        fo=math.sqrt(max(row.intensity,0)/result.metrics.intensity_scale)
        data.append((fo-modulus)*fc/modulus if modulus>1e-12 else 0j)
    coefficients=miller.array(miller.set(symmetry,
        flex.miller_index([(r.h,r.k,r.l) for r in result.observations]),anomalous_flag=True),
        data=flex.complex_double(data))
    # Map-only derivatives; never replace the original observation set with these arrays.
    coefficients=coefficients.as_non_anomalous_array().merge_equivalents().array().remove_systematic_absences()
    gridding=coefficients.crystal_gridding(resolution_factor=.25, symmetry_flags=maptbx.use_space_group_symmetry)
    grid=tuple(gridding.n_real())
    if math.prod(grid)>8_000_000:
        raise NativeInputError("native_map_grid_size_limit")
    map_object=coefficients.fft_map(crystal_gridding=gridding).apply_volume_scaling()
    real=map_object.real_map_unpadded(in_place=False)
    statistics=maptbx.statistics(real)
    params=maptbx.peak_search_parameters(peak_search_level=1,max_peaks=peak_count*20,
        peak_cutoff=0,interpolate=True,min_distance_sym_equiv=.5,
        min_cross_distance=.5,max_clusters=peak_count,general_positions_only=False)
    def search(array,sign):
        mapped=array.fft_map(crystal_gridding=gridding).apply_volume_scaling()
        cluster=mapped.peak_search(parameters=params).all(max_clusters=peak_count)
        return [{"fractional":list(site),"height_e_per_angstrom3":sign*float(height)}
                for site,height in zip(cluster.sites(),cluster.heights()) if height>0]
    peaks=search(coefficients,1)
    holes=search(coefficients.customized_copy(data=-coefficients.data()),-1)
    return {"result_sha256":result.sha256(),"map_type":"Fo-Fc", "units":"e/angstrom^3",
            "coefficient_policy":"(sqrt(max(I,0)/k)-abs(Fc))*exp(i*phase(Fc)); F000=0",
            "map_only_selection":"merge symmetry/Friedel coefficients; omit systematic absences",
            "input_observations":len(result.observations),"map_coefficients":coefficients.size(),
            "grid":list(grid),"resolution_factor":.25,"peak_count_limit_per_sign":peak_count,
            "symmetry_deduplication_min_angstrom":.5,"positive_peaks":peaks,"negative_holes":holes,
            "minimum_e_per_angstrom3":float(statistics.min()),
            "maximum_e_per_angstrom3":float(statistics.max()),
            "mean_e_per_angstrom3":float(statistics.mean()),
            "sigma_e_per_angstrom3":float(statistics.sigma()),
            "integral_electrons":float(flex.mean(real))*symmetry.unit_cell().volume(),
            "scientific_validation":"not_checked"}


def _dictionary():
    import iotbx.cif
    from iotbx.cif.validation import dictionary
    path=Path(iotbx.cif.__file__).parent/'dictionaries/cif_core.dic.gz'
    if not path.is_file():
        raise NativeInputError("native_local_cif_dictionary_missing")
    payload=path.read_bytes()
    # Never use smart_load_dictionary: it can contact remote registries on failure.
    document=iotbx.cif.reader(input_string=gzip.decompress(payload).decode()).model()
    return dictionary(document),hashlib.sha256(payload).hexdigest()


def export_result(result: NativeResult, density, formats):
    from iotbx import cif
    if not isinstance(formats,(list,tuple)) or len(set(formats))!=len(formats) or set(formats)-{"res","cif","fcf"}:
        raise NativeInputError("native_unsupported_export_format")
    snapshot=result.sha256()
    if density is not None and density.get("result_sha256") != snapshot:
        raise NativeInputError("native_density_result_mismatch")
    def fmt(x): return format(x,".15g")
    def base_block():
        block=cif.model.block()
        for key,value in zip(("_cell_length_a","_cell_length_b","_cell_length_c","_cell_angle_alpha","_cell_angle_beta","_cell_angle_gamma"),result.model.cell):
            block[key]=fmt(value)
        block['_space_group_name_Hall']=result.hall
        block['_diffrn_radiation_wavelength']=fmt(result.model.wavelength)
        block['_audit_creation_method']='AutoCryst cctbx_native backup engine; scientific validation pending'
        ops=cif.model.loop(header=('_space_group_symop_id','_space_group_symop_operation_xyz'))
        for i,op in enumerate(result.symmetry_operations,1): ops.add_row((str(i),op))
        block.add_loop(ops)
        return block
    exports={}
    if 'res' in formats:
        exports['res']=write_model(result.model)
    docs={}
    if 'cif' in formats:
        block=base_block()
        atoms=cif.model.loop(header=('_atom_site_label','_atom_site_type_symbol',
             '_atom_site_fract_x','_atom_site_fract_y','_atom_site_fract_z',
             '_atom_site_U_iso_or_equiv','_atom_site_adp_type','_atom_site_occupancy'))
        for site,occ in zip(result.model.sites,result.physical_occupancies):
            atoms.add_row((site.label,site.element,*map(fmt,site.fractional),fmt(site.u_iso),'Uiso',fmt(occ)))
        block.add_loop(atoms)
        types=cif.model.loop(header=('_atom_type_symbol',))
        for element in result.model.elements:
            types.add_row((element,))
        block.add_loop(types)
        metrics=result.metrics
        for key,value in (('_refine_ls_R_factor_all',metrics.r1_all),('_refine_ls_R_factor_gt',metrics.r1_observed),
            ('_refine_ls_wR_factor_ref',metrics.wr2),('_refine_ls_goodness_of_fit_ref',metrics.goof),
            ('_refine_ls_number_reflns',metrics.reflection_count),('_refine_ls_number_parameters',metrics.parameter_count)):
            block[key]=fmt(value) if value is not None else '?'
        block['_refine_ls_structure_factor_coef']='Fsqd'
        block['_refine_ls_weighting_scheme']='calc'
        a,b=result.model.weighting
        block['_refine_ls_weighting_details']=f'w=1/(sigma^2+(a*P)^2+b*k_weight*P); P=(max(I,0)+2*k_weight*Fc2)/3; a={fmt(a)}, b={fmt(b)}, k_weight={fmt(result.weight_scale)}'
        block['_reflns_threshold_expression']='I >= 2sigma(I)'
        block['_computing_structure_refinement']='AutoCryst native backup using cctbx/smtbx'
        if density is not None:
            block['_refine_diff_density_max']=fmt(density['maximum_e_per_angstrom3'])
            block['_refine_diff_density_min']=fmt(density['minimum_e_per_angstrom3'])
        doc=cif.model.cif();doc['native']=block;docs['cif']=doc
    if 'fcf' in formats:
        block=base_block()
        loop=cif.model.loop(header=('_refln_index_h','_refln_index_k','_refln_index_l',
            '_refln_F_squared_meas','_refln_F_squared_sigma','_refln_F_squared_calc','_refln_phase_calc'))
        for row in result.observations:
            fc=complex(row.fc_real,row.fc_imag)
            loop.add_row((str(row.h),str(row.k),str(row.l),fmt(row.intensity),fmt(row.sigma),
                          fmt(result.metrics.intensity_scale*abs(fc)**2),fmt(math.degrees(cmath.phase(fc)))))
        block.add_loop(loop)
        doc=cif.model.cif();doc['native']=block;docs['fcf']=doc
    validation={}
    if docs:
        dictionary,dictionary_sha256=_dictionary()
        for name,doc in docs.items():
            text=f'# AutoCryst immutable result sha256: {snapshot}\n'+str(doc)
            reparsed=cif.reader(input_string=text).model()
            diagnostics=io.StringIO()
            errors=reparsed.validate(dictionary,out=diagnostics)
            validation[name]={"dictionary_sha256":dictionary_sha256,"dictionary":dictionary.name,
                              "dictionary_version":dictionary.version,"errors":errors.error_count,
                              "warnings":errors.warning_count,"messages":diagnostics.getvalue(),
                              "network_used":False,"checkcif":"not_run"}
            if errors.error_count:
                raise NativeInputError("native_export_cif_dictionary_errors",diagnostics.getvalue())
            exports[name]=text
    if result.sha256()!=snapshot:
        raise NativeInputError("native_result_mutated_during_export")
    return {"result_sha256":snapshot,"files":exports,"sha256":{k:hashlib.sha256(v.encode()).hexdigest() for k,v in exports.items()},
            "validation":validation,"fcf_scale_convention":"observed original I/sigma; calculated k*|Fc|^2",
            "weight_scale":result.weight_scale,"intensity_scale":result.metrics.intensity_scale,
            "declared_prior":{"sfac":list(result.model.elements),"unit":list(result.model.unit)},
            "scientific_validation":"not_checked"}
