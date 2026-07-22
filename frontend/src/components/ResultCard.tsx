import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { formatProbability } from "@/lib/utils";
import type { PredictResponse } from "@/api/types";

export function ResultCard({ result }: { result: PredictResponse }) {
  const positive = result.prediction === 1;
  const pct = Math.round(result.probability * 100);

  return (
    <Card>
      <CardHeader className="flex-row items-center justify-between space-y-0">
        <CardTitle>Prediction</CardTitle>
        <Badge variant={positive ? "danger" : "success"}>
          {positive ? "Disease present (1)" : "No disease (0)"}
        </Badge>
      </CardHeader>
      <CardContent className="space-y-3">
        <div>
          <div className="mb-1 flex justify-between text-sm text-slate-600">
            <span>P(disease)</span>
            <span className="font-medium">{formatProbability(result.probability)}</span>
          </div>
          <div className="h-3 w-full overflow-hidden rounded-full bg-slate-100">
            <div
              className={positive ? "h-full bg-red-500" : "h-full bg-emerald-500"}
              style={{ width: `${pct}%` }}
              role="progressbar"
              aria-valuenow={pct}
              aria-valuemin={0}
              aria-valuemax={100}
            />
          </div>
        </div>
        <p className="text-sm text-slate-500">
          Model: <span className="font-medium text-slate-700">{result.model}</span>
        </p>
        <p className="border-t border-slate-100 pt-3 text-xs text-slate-500">{result.disclaimer}</p>
      </CardContent>
    </Card>
  );
}
