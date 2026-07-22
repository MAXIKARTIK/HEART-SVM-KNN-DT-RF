import { type ClassValue, clsx } from "clsx";
import { twMerge } from "tailwind-merge";

export function cn(...inputs: ClassValue[]): string {
  return twMerge(clsx(inputs));
}

export function formatProbability(probability: number): string {
  return `${(probability * 100).toFixed(1)}%`;
}
