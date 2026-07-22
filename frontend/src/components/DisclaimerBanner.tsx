import { AlertTriangle } from "lucide-react";

// Persistent educational disclaimer shown on every surface (Requirement 17.2).
export function DisclaimerBanner() {
  return (
    <div className="flex items-start gap-2 border-b border-amber-200 bg-amber-50 px-4 py-2 text-sm text-amber-900">
      <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
      <p>
        <strong>Educational only, not a medical device.</strong> This tool does not provide
        medical advice, diagnosis, or treatment. Consult a qualified healthcare professional.
      </p>
    </div>
  );
}
