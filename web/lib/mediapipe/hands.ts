type HandCategory = { categoryName?: string; score?: number };

/** Keep both detections even when the handedness classifier gives them the same label. */
export function orderHands<T>(landmarks: T[], handedness: HandCategory[][]) {
  const detections = landmarks.map((points, index) => ({ points, category: handedness[index]?.[0] }))
    .sort((a, b) => (b.category?.score ?? 0) - (a.category?.score ?? 0));
  let left: T | undefined;
  let right: T | undefined;
  let collisions = 0;
  for (const { points, category } of detections) {
    if (category?.categoryName === 'Left' && left === undefined) left = points;
    else if (category?.categoryName === 'Right' && right === undefined) right = points;
    else {
      if (category?.categoryName === 'Left' || category?.categoryName === 'Right') collisions++;
      if (left === undefined) left = points;
      else if (right === undefined) right = points;
    }
  }
  return { left, right, collisions };
}
