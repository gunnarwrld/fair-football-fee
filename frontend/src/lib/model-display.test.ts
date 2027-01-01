import { describe, expect, it } from "vitest";

import { displayCoverageForLevel, intervalCaption, injuryHistoryMessage, modelBoundsErrorMessage } from "./model-display";

describe("displayCoverageForLevel", () => {
  it("selects the configured display interval instead of the first object entry", () => {
    const coverage = {
      "0.9": { coverage: 0.91, ci: { ci_low: 0.89, ci_high: 0.93 }, median_factor: 1.8 },
      "0.8": { coverage: 0.82, ci: { ci_low: 0.80, ci_high: 0.84 }, median_factor: 1.5 },
    };

    expect(displayCoverageForLevel(coverage, 0.8)).toEqual({ level: "0.8", coverage: coverage["0.8"] });
  });
});

describe("modelBoundsErrorMessage", () => {
  it("turns a failed model load into an explicit controls error", () => {
    expect(modelBoundsErrorMessage(new Error("API unavailable"))).toBe(
      "What-if controls are unavailable because model bounds could not be loaded. API unavailable",
    );
  });
});

describe("injuryHistoryMessage", () => {
  it("hides injury totals when this deployment does not show them", () => {
    expect(
      injuryHistoryMessage({
        injury_details_shown: false,
        injury_days_12m: 18,
        injury_days_24m: 40,
        injury_count_24m: 3,
      }),
    ).toBe("Injury details are not shown in this deployment. The model still uses injury history as an input.");
  });

  it("shows the recorded totals when injury details are shown", () => {
    expect(
      injuryHistoryMessage({
        injury_details_shown: true,
        injury_days_12m: 18,
        injury_days_24m: 40,
        injury_count_24m: 3,
      }),
    ).toBe("18 days injured in the last 12 months, 40 in the last 24 (3 injuries).");
  });

  it("says the player is missing from the injury source only when details are shown and values are null", () => {
    expect(
      injuryHistoryMessage({
        injury_details_shown: true,
        injury_days_12m: null,
        injury_days_24m: null,
        injury_count_24m: null,
      }),
    ).toBe("Not in the injury source, so the model treats it as unknown.");
    expect(
      injuryHistoryMessage({
        injury_details_shown: false,
        injury_days_12m: null,
        injury_days_24m: null,
        injury_count_24m: null,
      }),
    ).toBe("Injury details are not shown in this deployment. The model still uses injury history as an input.");
  });
});

describe("intervalCaption", () => {
  const model = { model_version: "v1", test_metrics: { coverage: { "0.8": { coverage: 0.77 } } } };

  it("distinguishes the target from measured coverage of valuations", () => {
    expect(intervalCaption(0.8, "v1", model)).toBe("The target is 80% coverage. The range covered 77.0% of test valuations.");
  });

  it("reports only the target without matching measurements", () => {
    expect(intervalCaption(0.8, "v1")).toBe("The target is 80% coverage.");
    expect(intervalCaption(0.8, "v2", model)).toBe("The target is 80% coverage.");
    expect(intervalCaption(0.9, "v1", model)).toBe("The target is 90% coverage.");
    expect(intervalCaption(0.8, "v1", { ...model, test_metrics: {} })).toBe("The target is 80% coverage.");
  });
});
