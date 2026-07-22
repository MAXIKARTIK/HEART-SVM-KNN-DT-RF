import { useMutation, useQuery } from "@tanstack/react-query";

import { api } from "./client";
import type { HeartInput } from "./types";

export function useModels() {
  return useQuery({ queryKey: ["models"], queryFn: api.getModels, staleTime: 60_000 });
}

export function usePredict() {
  return useMutation({ mutationFn: (input: HeartInput) => api.predict(input) });
}

export function useExplain() {
  return useMutation({
    mutationFn: (args: { features: HeartInput; prediction: number; question?: string }) =>
      api.explain(args.features, args.prediction, args.question),
  });
}

export function useSubmitBatch() {
  return useMutation({
    mutationFn: (args: { file: File; model?: string }) => api.submitBatch(args.file, args.model),
  });
}

export function useBatchJob(jobId: string | null) {
  return useQuery({
    queryKey: ["batch", jobId],
    queryFn: () => api.getBatch(jobId as string),
    enabled: Boolean(jobId),
    refetchInterval: (query) => {
      const status = query.state.data?.status;
      return status === "completed" || status === "failed" ? false : 1500;
    },
  });
}
