export type RankedSign = { label: string; prob: number; rank: number };

/** Every label with its probability, most likely first. */
export function rankSigns(probs: number[], labels: string[]): RankedSign[] {
  // A mismatch means the page and the server disagree about the model; show nothing rather than mislabel.
  if (probs.length !== labels.length) return [];
  return labels
    .map((label, i) => ({ label, prob: probs[i] }))
    .sort((a, b) => b.prob - a.prob)
    .map((s, i) => ({ ...s, rank: i + 1 }));
}
