import { useModels } from "@/api/hooks";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";

const METRIC_KEYS: { key: string; label: string }[] = [
  { key: "accuracy", label: "Accuracy" },
  { key: "precision_1", label: "Precision (disease)" },
  { key: "recall_1", label: "Recall (disease)" },
  { key: "f1_1", label: "F1 (disease)" },
];

function pct(value: number | undefined): string {
  return value === undefined ? "—" : `${(value * 100).toFixed(0)}%`;
}

export function ComparePage() {
  const { data, isLoading } = useModels();

  return (
    <div className="space-y-4">
      <div>
        <h1 className="text-2xl font-bold">Model comparison</h1>
        <p className="text-sm text-slate-500">
          Test-set metrics for the four models. Default served model: {data?.default ?? "…"}.
        </p>
      </div>

      <Card>
        <CardHeader>
          <CardTitle>Metrics</CardTitle>
        </CardHeader>
        <CardContent>
          {isLoading ? (
            <p className="text-sm text-slate-500">Loading…</p>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-sm">
                <thead>
                  <tr className="border-b text-left text-slate-500">
                    <th className="py-2 pr-4">Model</th>
                    {METRIC_KEYS.map((m) => (
                      <th key={m.key} className="py-2 pr-4">
                        {m.label}
                      </th>
                    ))}
                    <th className="py-2">Serving</th>
                  </tr>
                </thead>
                <tbody>
                  {data?.models.map((model) => (
                    <tr key={model.id} className="border-b border-slate-100">
                      <td className="py-2 pr-4 font-medium">{model.id}</td>
                      {METRIC_KEYS.map((m) => (
                        <td key={m.key} className="py-2 pr-4">
                          {pct(model.metrics?.[m.key])}
                        </td>
                      ))}
                      <td className="py-2">
                        {model.production && <Badge variant="success">Production</Badge>}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
          <p className="mt-4 text-xs text-slate-500">
            Note: SVM is exposed for a recall-first story — it trades precision (more false
            positives) for higher recall on the disease class.
          </p>
        </CardContent>
      </Card>
    </div>
  );
}
