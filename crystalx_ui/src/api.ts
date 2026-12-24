import type {
  Capabilities,
  CreateRunPayload,
  DataDiagnosis,
  DensityGridPayload,
  EditActionPayload,
  PlatonResult,
  RunListItem,
  RunSnapshot,
  ScenePayload,
} from './types';

async function parseJson<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const body = await res.json();
      if (body && typeof body.detail === 'string') {
        detail = body.detail;
      }
    } catch {
      // ignore non-json error body
    }
    throw new Error(detail);
  }
  return (await res.json()) as T;
}

export const api = {
  async capabilities(): Promise<Capabilities> {
    return parseJson(await fetch('/api/system/capabilities'));
  },

  async uploadProject(
    insFile: File,
    hklFile: File,
    label: string,
    resFile?: File | null,
    fcfFile?: File | null
  ): Promise<DataDiagnosis> {
    const fd = new FormData();
    fd.append('ins_file', insFile);
    fd.append('hkl_file', hklFile);
    fd.append('label', label);
    if (resFile) fd.append('res_file', resFile);
    if (fcfFile) fd.append('fcf_file', fcfFile);
    return parseJson(await fetch('/api/projects/upload', { method: 'POST', body: fd }));
  },

  async loadDemo(demoId: string): Promise<DataDiagnosis> {
    return parseJson(await fetch(`/api/projects/demo/${encodeURIComponent(demoId)}`, { method: 'POST' }));
  },

  async diagnosePrior(
    projectId: string,
    prior: { enantiopure: boolean | null; amino_acid_hand?: string | null }
  ): Promise<DataDiagnosis> {
    return parseJson(
      await fetch(`/api/projects/${encodeURIComponent(projectId)}/diagnose-prior`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(prior),
      })
    );
  },

  async applySubgroup(projectId: string): Promise<DataDiagnosis> {
    return parseJson(
      await fetch(`/api/projects/${encodeURIComponent(projectId)}/apply-subgroup`, { method: 'POST' })
    );
  },

  async applyComposition(
    projectId: string,
    prior: {
      declared_elements: string[];
      enantiopure?: boolean | null;
      amino_acid_hand?: string | null;
    }
  ): Promise<DataDiagnosis> {
    return parseJson(
      await fetch(`/api/projects/${encodeURIComponent(projectId)}/apply-composition`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(prior),
      })
    );
  },

  async listRuns(): Promise<RunListItem[]> {
    const data = await parseJson<{ runs: RunListItem[] }>(await fetch('/api/runs'));
    return data.runs;
  },

  async createRun(payload: CreateRunPayload): Promise<RunSnapshot> {
    return parseJson(
      await fetch('/api/runs', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      })
    );
  },

  async getRun(runId: string): Promise<RunSnapshot> {
    return parseJson(await fetch(`/api/runs/${encodeURIComponent(runId)}`));
  },

  async cancelRun(runId: string): Promise<RunSnapshot> {
    return parseJson(await fetch(`/api/runs/${encodeURIComponent(runId)}/cancel`, { method: 'POST' }));
  },

  streamRun(runId: string, onUpdate: (snap: RunSnapshot) => void, onDone?: () => void): EventSource {
    const es = new EventSource(`/api/runs/${encodeURIComponent(runId)}/stream`);
    es.onmessage = (ev) => {
      try {
        const snap = JSON.parse(ev.data) as RunSnapshot;
        onUpdate(snap);
        if (['completed', 'failed', 'blocked', 'cancelled'].includes(snap.phase)) {
          es.close();
          onDone?.();
        }
      } catch {
        // ignore parse error
      }
    };
    es.onerror = () => {
      es.close();
      onDone?.();
    };
    return es;
  },

  async getScene(
    runId: string,
    revision: string = 'latest',
    mode: 'asymmetric' | 'molecule' | 'packing' = 'molecule'
  ): Promise<ScenePayload> {
    const qs = new URLSearchParams({ revision, mode });
    return parseJson(await fetch(`/api/runs/${encodeURIComponent(runId)}/scene?${qs}`));
  },

  async getDensity(
    runId: string,
    revision: string = 'latest',
    mapType: 'fofc' | '2fofc' = 'fofc'
  ): Promise<DensityGridPayload> {
    const qs = new URLSearchParams({ revision, map_type: mapType });
    return parseJson(await fetch(`/api/runs/${encodeURIComponent(runId)}/density?${qs}`));
  },

  async applyEdit(runId: string, payload: EditActionPayload): Promise<ScenePayload> {
    return parseJson(
      await fetch(`/api/runs/${encodeURIComponent(runId)}/edit`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      })
    );
  },

  async runPlaton(runId: string, revision: string = 'latest'): Promise<PlatonResult> {
    const qs = new URLSearchParams({ revision });
    return parseJson(await fetch(`/api/runs/${encodeURIComponent(runId)}/platon?${qs}`, { method: 'POST' }));
  },

  exportUrl(runId: string, artifact: 'cif' | 'res' | 'fcf' | 'lst' | 'bundle', revision: string = 'latest'): string {
    const qs = new URLSearchParams({ revision });
    return `/api/runs/${encodeURIComponent(runId)}/export/${artifact}?${qs}`;
  },
};
