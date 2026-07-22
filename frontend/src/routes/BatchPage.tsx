import { useState } from "react";

import { useBatchJob, useSubmitBatch } from "@/api/hooks";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { formatProbability } from "@/lib/utils";

export function BatchPage() {
  const [file, setFile] = useState<File | null>(null);
  const [jobId, setJobId] = useState<string | null>(null);
  const submit = useSubmitBatch();
  const job = useBatchJob(jobId);

  const onSubmit = () => {
    if (!file) return;
    submit.mutate(
      { file },
      { onSuccess: (accepted) => setJobId(accepted.id) },
    );
  };

  const data = job.data;

  return (
    <div className="space-y-4">
      <div>
        <h1 className="text-2xl font-bold">Batch scoring</h1>
        <p className="text-sm text-slate-500">
          Upload a CSV of patient records (same 13 columns) to score many at once.
        </p>
      </div>

      <Card>
        <CardHeader>
          <CardTitle>Upload CSV</CardTitle>
        </CardHeader>
        <CardContent className="space-y-3">
          <input
            type="file"
            accept=".csv,text/csv"
            onChange={(e) => setFile(e.target.files?.[0] ?? null)}
            className="block text-sm"
          />
          <Button onClick={onSubmit} disabled={!file || submit.isPending}>
            {submit.isPending ? "Uploading…" : "Start batch job"}
          </Button>
          {submit.isError && (
            <p className="text-sm text-red-600">
              Upload rejected (file too large, too many rows, or auth).
            </p>
          )}
        </CardContent>
      </Card>

      {jobId && (
        <Card>
          <CardHeader className="flex-row items-center justify-between space-y-0">
            <CardTitle>Job {jobId.slice(0, 8)}…</CardTitle>
            <Badge
              variant={
                data?.status === "completed"
                  ? "success"
                  : data?.status === "failed"
                    ? "danger"
                    : "warning"
              }
            >
              {data?.status ?? "pending"}
            </Badge>
          </CardHeader>
          <CardContent className="space-y-3">
            {data?.error && <p className="text-sm text-red-600">{data.error}</p>}
            {data?.results && data.results.length > 0 && (
              <div className="overflow-x-auto">
                <table className="w-full text-sm">
                  <thead>
                    <tr className="border-b text-left text-slate-500">
                      <th className="py-2 pr-4">Row</th>
                      <th className="py-2 pr-4">Prediction</th>
                      <th className="py-2">P(disease)</th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.results.map((r) => (
                      <tr key={r.row} className="border-b border-slate-100">
                        <td className="py-2 pr-4">{r.row}</td>
                        <td className="py-2 pr-4">
                          {r.prediction === 1 ? "Disease (1)" : "No disease (0)"}
                        </td>
                        <td className="py-2">{formatProbability(r.probability)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
            {data?.disclaimer && (
              <p className="border-t border-slate-100 pt-3 text-xs text-slate-500">
                {data.disclaimer}
              </p>
            )}
          </CardContent>
        </Card>
      )}
    </div>
  );
}
