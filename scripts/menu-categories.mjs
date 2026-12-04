/** First matching rule wins. Whole-word pie avoids classifying "piece" as dessert. */
const RULES = [
  [/shake|mccafe|smoothie|frapp|sundae|cone|mcflurry|\bpies?\b|cookie/i, 'desserts'],
  [/salad/i, 'salads'],
  [/biscuit|mcgriddle|mcmuffin|hotcake|burrito|breakfast|sausage.*egg|egg.*sausage/i, 'breakfast'],
  [/fries|hash brown|apple slices|mozzarella|nugget|onion ring/i, 'sides'],
  [/chicken|mcchicken|tender|filet|fish|club/i, 'chicken'],
  [/burger|mac|quarter pounder|cheeseburger|hamburger|slider/i, 'burgers'],
  [/coffee|soda|coke|drink|juice|milk|water|tea|latte|mocha/i, 'drinks'],
];

export function categorize(item) {
  return RULES.find(([pattern]) => pattern.test(item))?.[1] ?? 'other';
}
