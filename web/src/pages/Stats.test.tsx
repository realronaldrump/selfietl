import { expect, it } from "vitest";
import type { Project } from "@/api/client";
import { buildStatsView } from "@/pages/Stats";

it("counts today's saved selfie once, fills empty months and centers pose proxies", () => {
  const stats = {
    today: "2024-03-11",
    timeline: ["2024-01-01", "2024-03-09", "2024-03-10", "2024-03-10", "2024-03-11", "2024-03-12"]
      .map((date) => ({ date, quality: null, skipped: true })),
    pose: [8, 10, 11].map((pitch) => ({ date: "2024-03-11", pitch, yaw: 0, roll: null })),
    total: 6, skipped: 6, eye_open: [],
    photos_by_month: [{ month: "2024-01", count: 1 }, { month: "2024-03", count: 5 }],
  };
  const view = buildStatsView(stats, {} as Project);
  expect(view.currentStreakLength).toBe(3);
  expect(view.longestStreak?.length).toBe(3);
  expect(view.savedDates).toBe(4);
  expect(view.avgPerMonth).toBe(2);
  expect(view.months[1].count).toBe(0);
  expect(view.pose.map((item) => item.pitch)).toEqual([-2, 0, 1]);
  expect(view.timeline[0].flaggedQuality).toBeNull();
  expect(buildStatsView({ ...stats, today: "2024-03-13" }, {} as Project).currentStreakLength).toBe(4);
});
