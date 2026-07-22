import { Label } from "@/components/ui/label";
import { Select } from "@/components/ui/select";
import { useModels } from "@/api/hooks";

interface ModelSelectorProps {
  value: string;
  onChange: (model: string) => void;
}

const LABELS: Record<string, string> = {
  decision_tree: "Decision Tree",
  random_forest: "Random Forest (default, balanced)",
  knn: "K-Nearest Neighbors",
  svm: "SVM (recall-first)",
};

export function ModelSelector({ value, onChange }: ModelSelectorProps) {
  const { data, isLoading } = useModels();
  const models = data?.models ?? [];

  return (
    <div className="space-y-1.5">
      <Label htmlFor="model">Model</Label>
      <Select id="model" value={value} onChange={(e) => onChange(e.target.value)}>
        {isLoading && <option>Loading…</option>}
        {models.map((m) => (
          <option key={m.id} value={m.id}>
            {LABELS[m.id] ?? m.id}
            {m.metrics?.recall_1 !== undefined
              ? ` — recall ${(m.metrics.recall_1 * 100).toFixed(0)}%`
              : ""}
          </option>
        ))}
      </Select>
      <p className="text-xs text-slate-500">
        SVM trades precision (more false positives) for higher recall on the disease class.
      </p>
    </div>
  );
}
