import { useState } from "react";

import { useExplain } from "@/api/hooks";
import type { HeartInput } from "@/api/types";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Textarea } from "@/components/ui/textarea";

interface ExplainPanelProps {
  features: HeartInput;
  prediction: number;
}

export function ExplainPanel({ features, prediction }: ExplainPanelProps) {
  const [question, setQuestion] = useState("");
  const explain = useExplain();

  return (
    <Card>
      <CardHeader>
        <CardTitle>Explain this result (educational)</CardTitle>
      </CardHeader>
      <CardContent className="space-y-3">
        <Textarea
          placeholder="Optional: ask a general, educational question about the factors…"
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
        />
        <Button
          onClick={() => explain.mutate({ features, prediction, question })}
          disabled={explain.isPending}
        >
          {explain.isPending ? "Thinking…" : "Explain"}
        </Button>

        {explain.data && (
          <div className="space-y-2">
            {explain.data.status !== "ok" && (
              <p className="text-xs font-medium uppercase text-amber-700">
                {explain.data.status}
              </p>
            )}
            <p className="whitespace-pre-wrap text-sm text-slate-700">
              {explain.data.explanation}
            </p>
            {explain.data.citations.length > 0 && (
              <div className="border-t border-slate-100 pt-2">
                <p className="text-xs font-semibold text-slate-600">Sources</p>
                <ul className="mt-1 space-y-1">
                  {explain.data.citations.map((c, i) => (
                    <li key={i} className="text-xs text-slate-500">
                      <span className="font-medium">{c.source}</span>: {c.snippet}
                    </li>
                  ))}
                </ul>
              </div>
            )}
          </div>
        )}
        {explain.isError && (
          <p className="text-sm text-red-600">Explanation request failed. Please try again.</p>
        )}
      </CardContent>
    </Card>
  );
}
