import { PredictionForm } from "@/components/PredictionForm";

export function PredictPage() {
  return (
    <div className="space-y-4">
      <div>
        <h1 className="text-2xl font-bold">Single prediction</h1>
        <p className="text-sm text-slate-500">
          Classify one patient record with a selectable model and get an educational explanation.
        </p>
      </div>
      <PredictionForm />
    </div>
  );
}
