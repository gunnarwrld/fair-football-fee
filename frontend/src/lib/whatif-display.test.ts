import { expect, it } from "vitest";

import { whatIfDisplay } from "./whatif-display";

const first = { age_years: 23, goals_last_12m: 4 };
const next = { ...first, goals_last_12m: 6 };

it("matches returned inputs in any order", () => {
  expect(whatIfDisplay(first, first, { goals_last_12m: 4, age_years: 23 })).toBe("ready");
});

it("hides the old estimate during debounce and after a late response", () => {
  expect(whatIfDisplay(next, first, first)).toBe("pending");
  expect(whatIfDisplay(next, next, undefined)).toBe("pending");
  expect(whatIfDisplay(next, next, first)).toBe("pending");
  expect(whatIfDisplay(next, next, next)).toBe("ready");
});

it("stays idle after reset even if a pending request completes", () => {
  expect(whatIfDisplay({}, first, undefined)).toBe("idle");
  expect(whatIfDisplay({}, first, first)).toBe("idle");
});
