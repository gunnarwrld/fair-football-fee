import { formatValue } from "./format";

export interface CoverageSummary {
  coverage: number;
  ci: { ci_low: number; ci_high: number };
  median_factor: number;
}

export function displayCoverageForLevel(
  coverage: Record<string, CoverageSummary> | undefined,
  displayLevel: number,
): { level: string; coverage: CoverageSummary } | undefined {
  const level = String(displayLevel);
  const selected = coverage?.[level];
  return selected ? { level, coverage: selected } : undefined;
}

export function modelBoundsErrorMessage(error: unknown): string {
  const reason = error instanceof Error && error.message ? ` ${error.message}` : "";
  return `What-if controls are unavailable because model bounds could not be loaded.${reason}`;
}

export function injuryHistoryMessage(context: {
  injury_details_shown: boolean;
  injury_days_12m: number | null;
  injury_days_24m: number | null;
  injury_count_24m: number | null;
}): string {
  if (!context.injury_details_shown) {
    return "Injury details are not shown in this deployment. The model still uses injury history as an input.";
  }
  if (context.injury_days_12m === null || context.injury_days_12m === undefined) {
    return "Not in the injury source, so the model treats it as unknown.";
  }
  return `${formatValue(context.injury_days_12m)} days injured in the last 12 months, ${formatValue(context.injury_days_24m)} in the last 24 (${formatValue(context.injury_count_24m)} injuries).`;
}
