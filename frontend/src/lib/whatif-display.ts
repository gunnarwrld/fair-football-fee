import type { InputName, Scenario } from "./api";

/** A stable key for a scenario: the same inputs in any order hit the same cache entry. */
export function scenarioKey(scenario: Scenario): string {
  const names = Object.keys(scenario).sort() as InputName[];
  return JSON.stringify(names.map((name) => [name, scenario[name]]));
}

export function whatIfDisplay(current: Scenario, requested: Scenario, returned?: Scenario, error?: unknown) {
  if (!Object.keys(current).length) return "idle";
  const key = scenarioKey(current);
  if (key !== scenarioKey(requested)) return "pending";
  if (error) return "error";
  return returned && key === scenarioKey(returned) ? "ready" : "pending";
}
