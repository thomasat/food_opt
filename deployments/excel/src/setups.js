// Two set-ups to look at or copy. Only the yogurt has results, and they are the pilot's own: data/samples/yogurt_pilot,
// 30 plant-based yogurts rated by 5 trained panelists (medians). Rounds 1 and 2 were random starts.
const ingredient = (name, low, high, more = {}) => ({ name, type: "Ingredient", low, high, calculation: "", properties: {}, ...more });

// Round, seven amounts (g), four ratings (0 to 15)
export const PILOT = [
  [1,53.13,35.07,1.58,0.56,2.39,1.04,0.2,5.5,3,9,12],
  [1,57.08,25.01,2.82,1.18,0.55,1.78,0.44,6,4,8,13],
  [1,57.62,39.96,0.06,0.06,0.81,2.48,0.37,8,4,5,13],
  [2,59.02,34.18,0.87,1.64,2.42,2.38,0.45,10,4,8,12],
  [2,55.05,30.92,2.58,0.64,1.3,1.79,0.34,8,3,8,12],
  [2,51.03,40.57,0.72,1.14,0.18,1.52,0.58,9,4,6,12],
  [3,53.42,41.41,0,0.64,0.3,2.37,0.55,10,4.5,6,12],
  [3,60.82,35.21,0,0,0,2.22,0.45,9,4,1,12],
  [3,52.67,42,0,1.27,0.07,2.3,0.38,9,4,7,13],
  [4,51.84,41.22,0.6,0.21,1.73,2.52,0.58,12,5,7,12],
  [4,52.57,42,0,0.87,0.16,2.6,0.49,13,6,5,10],
  [4,50.51,42,0,1.8,1.35,2.6,0.42,13,6,7,10],
  [5,52.16,42,0,0,1.8,2.1,0.63,12,7,6,12],
  [5,51.23,42,2.19,0,0.07,2.6,0.59,13,6,3,11],
  [5,54,39.01,0,0,2.5,2.6,0.57,13,7,7,11],
  [6,51.27,42,0.55,0.38,1.28,2.6,0.6,12,5,4,13],
  [6,50.24,42,0.76,0.16,1.35,2.6,0.58,12,5,4,13],
  [6,52.27,40.91,0.45,0.55,1.26,2.6,0.65,13,7,4,12],
  [7,49.65,42,1.31,0.36,1.12,2.6,0.65,12,5,4.5,12.5],
  [7,51.01,42,0,0.28,1.15,2.6,0.65,11,6,4,12],
  [7,49.01,42,2.2,0.3,1.12,2.6,0.46,12,5,5,12.5],
  [8,50.21,42,1.34,0.36,1.25,2.58,0.48,11.5,4.5,4.5,13],
  [8,50.23,41.96,1.19,0.68,1.51,2.11,0.45,11.5,5,5,12.5],
  [8,51.77,42,1.34,0.29,1.2,1.61,0.47,11,5.5,5,12.5],
  [9,49.05,42,1.86,0.15,1.42,2.6,0.61,13,4,4,12.5],
  [9,49.62,42,1.74,0.15,1.37,2.6,0.21,12.5,5,4.5,13],
  [9,48.96,42,1.79,0.32,1.37,2.6,0.65,13.5,6,5,12],
  [10,49.49,42,1.84,0,1.46,2.6,0.3,12,4,4.5,13],
  [10,48.38,42,2.44,0,1.71,2.6,0.57,13,5,5,12.5],
  [10,50.38,42,1.28,0,1.29,2.6,0.15,11.5,4,3.5,13],
];
export const PILOT_ROUNDS = 10, PILOT_SHOWN = 6;

export const yogurt = {
  size: null,
  ingredients: [["Coconut cream", 46, 61], ["Tap water", 25, 42], ["Lemon juice", 0, 3.2], ["Salt", 0, 1.8], ["Nutritional yeast", 0, 2.5], ["Tapioca starch", .9, 2.6], ["Xanthan gum", .15, .65]].map(i => ingredient(...i)),
  measurements: [["Consistency", 12], ["Creaminess", 5], ["Tanginess", 5], ["Uniformity", 13]].map(([name, target]) => ({ name, goal: "Target", target, share: null, min: 0, max: 15 })),
  limits: [{ text: "All ingredients", low: 97.69, high: 98.69 }],
};
const NAMES = yogurt.ingredients.map(i => i.name), RATED = yogurt.measurements.map(m => m.name);
export const pilotRounds = (from, to = from) => PILOT.map((p, i) => ({ number: i + 1, round: p[0], note: p[0] < 3 ? "Random start" : "",
  amounts: Object.fromEntries(NAMES.map((n, j) => [n, p[1 + j]])), scores: Object.fromEntries(RATED.map((n, j) => [n, p[8 + j]])) })).filter(r => r.round >= from && r.round <= to);

const COST = "Cost ($/kg)";
export const burger = {
  size: 100,
  properties: [COST],
  ingredients: [
    ingredient("Textured protein", 9, 14, { properties: { [COST]: 5.2 } }),
    ingredient("Hydration water", null, null, { calculation: "2.2 * Textured protein", properties: { [COST]: 0 } }),
    ingredient("Remaining water", null, null, { calculation: "Fill to total", properties: { [COST]: 0 } }),
    ingredient("Dry blend", 15, 18, { properties: { [COST]: 6.4 } }),
    ingredient("Wheat gluten", 3.5, 6, { properties: { [COST]: 4.1 } }),
    ingredient("Coconut oil", 6, 10, { properties: { [COST]: 3.8 } }),
    ingredient("Sunflower oil", 2, 5, { properties: { [COST]: 2.6 } }),
    ingredient("Mixing time", 45, 150, { type: "Process setting", unit: "s" }),
  ],
  measurements: [{ name: "Firmness", goal: "Target", target: 6, share: 45 }, { name: "Juiciness", goal: "Target", target: 7, share: 35 }, { name: "Beany taste", goal: "Lower is better", target: null, share: 20 }],
  limits: [{ text: COST, low: null, high: 2.4 }],
  parts: [{ of: "Dry blend", name: "Pea protein isolate", percent: 60 }, { of: "Dry blend", name: "Methylcellulose", percent: 15 }, { of: "Dry blend", name: "Potato starch", percent: 25 }],
};
