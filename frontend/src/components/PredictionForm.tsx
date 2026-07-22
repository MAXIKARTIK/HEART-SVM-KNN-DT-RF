import { useState } from "react";

import { usePredict } from "@/api/hooks";
import type { HeartInput } from "@/api/types";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Select } from "@/components/ui/select";
import { ExplainPanel } from "./ExplainPanel";
import { ModelSelector } from "./ModelSelector";
import { ResultCard } from "./ResultCard";

type FieldType = "number" | "select";

interface FieldSpec {
  name: keyof HeartInput;
  label: string;
  type: FieldType;
  min?: number;
  max?: number;
  step?: number;
  options?: { value: number; label: string }[];
}

const opts = (values: number[]) => values.map((v) => ({ value: v, label: String(v) }));

// Client-side validation matches the C2 ranges (Requirement 19.2).
const FIELDS: FieldSpec[] = [
  { name: "age", label: "Age (1-120)", type: "number", min: 1, max: 120 },
  { name: "sex", label: "Sex", type: "select", options: [
      { value: 1, label: "Male (1)" }, { value: 0, label: "Female (0)" }] },
  { name: "cp", label: "Chest pain type", type: "select", options: opts([0, 1, 2, 3]) },
  { name: "trestbps", label: "Resting BP (mm Hg)", type: "number", min: 1, max: 400 },
  { name: "chol", label: "Cholesterol (mg/dl)", type: "number", min: 1, max: 1000 },
  { name: "fbs", label: "Fasting blood sugar > 120", type: "select", options: opts([0, 1]) },
  { name: "restecg", label: "Resting ECG", type: "select", options: opts([0, 1, 2]) },
  { name: "thalach", label: "Max heart rate", type: "number", min: 1, max: 400 },
  { name: "exang", label: "Exercise-induced angina", type: "select", options: opts([0, 1]) },
  { name: "oldpeak", label: "ST depression (oldpeak)", type: "number", min: 0, max: 10, step: 0.1 },
  { name: "slope", label: "ST slope", type: "select", options: opts([0, 1, 2]) },
  { name: "ca", label: "Major vessels (ca)", type: "select", options: opts([0, 1, 2, 3, 4]) },
  { name: "thal", label: "Thalassemia (thal)", type: "select", options: opts([0, 1, 2, 3]) },
];

const DEFAULTS: HeartInput = {
  age: 54, sex: 1, cp: 0, trestbps: 130, chol: 246, fbs: 0, restecg: 1,
  thalach: 150, exang: 0, oldpeak: 1.4, slope: 1, ca: 0, thal: 2, model: "random_forest",
};

function validate(input: HeartInput): string | null {
  for (const field of FIELDS) {
    const value = input[field.name] as number;
    if (Number.isNaN(value)) return `${field.label} is required`;
    if (field.min !== undefined && value < field.min) return `${field.label} must be >= ${field.min}`;
    if (field.max !== undefined && value > field.max) return `${field.label} must be <= ${field.max}`;
  }
  return null;
}

export function PredictionForm() {
  const [form, setForm] = useState<HeartInput>(DEFAULTS);
  const [error, setError] = useState<string | null>(null);
  const predict = usePredict();

  const update = (name: keyof HeartInput, raw: string) => {
    setForm((prev) => ({ ...prev, [name]: raw === "" ? Number.NaN : Number(raw) }));
  };

  const onSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const validationError = validate(form);
    setError(validationError);
    if (!validationError) predict.mutate(form);
  };

  return (
    <div className="grid gap-6 lg:grid-cols-2">
      <Card>
        <CardHeader>
          <CardTitle>Patient record</CardTitle>
        </CardHeader>
        <CardContent>
          <form onSubmit={onSubmit} className="space-y-4">
            <ModelSelector
              value={form.model ?? "random_forest"}
              onChange={(model) => setForm((prev) => ({ ...prev, model }))}
            />
            <div className="grid grid-cols-2 gap-3">
              {FIELDS.map((field) => (
                <div key={field.name} className="space-y-1.5">
                  <Label htmlFor={field.name}>{field.label}</Label>
                  {field.type === "select" ? (
                    <Select
                      id={field.name}
                      value={String(form[field.name])}
                      onChange={(e) => update(field.name, e.target.value)}
                    >
                      {field.options?.map((o) => (
                        <option key={o.value} value={o.value}>
                          {o.label}
                        </option>
                      ))}
                    </Select>
                  ) : (
                    <Input
                      id={field.name}
                      type="number"
                      min={field.min}
                      max={field.max}
                      step={field.step ?? 1}
                      value={Number.isNaN(form[field.name] as number) ? "" : String(form[field.name])}
                      onChange={(e) => update(field.name, e.target.value)}
                    />
                  )}
                </div>
              ))}
            </div>
            {error && <p className="text-sm text-red-600">{error}</p>}
            <Button type="submit" disabled={predict.isPending} className="w-full">
              {predict.isPending ? "Predicting…" : "Predict"}
            </Button>
            {predict.isError && (
              <p className="text-sm text-red-600">
                Prediction failed (check API key / connection).
              </p>
            )}
          </form>
        </CardContent>
      </Card>

      <div className="space-y-6">
        {predict.data ? (
          <>
            <ResultCard result={predict.data} />
            <ExplainPanel features={form} prediction={predict.data.prediction} />
          </>
        ) : (
          <Card>
            <CardContent className="p-6 text-sm text-slate-500">
              Enter a record and choose a model, then select Predict. Random Forest is the
              default balanced model; all four models are selectable.
            </CardContent>
          </Card>
        )}
      </div>
    </div>
  );
}
