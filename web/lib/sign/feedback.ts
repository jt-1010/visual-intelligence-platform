import type { SignFeedback } from './protocol';

export function handFramingHint(overlay: {
  left: { x: number; y: number }[] | null;
  right: { x: number; y: number }[] | null;
}): string | null {
  const clipped = [overlay.left, overlay.right].some((hand) => hand?.some((p) =>
    p.x < .02 || p.x > .98 || p.y < .02 || p.y > .98));
  return clipped ? 'Keep your whole hand, including fingertips and wrist, inside the camera view.' : null;
}

export function signGuidance(feedback: SignFeedback | null, handsVisible: number): string {
  if (!feedback) return handsVisible ? 'Reading your signing…' : 'Raise your hands with your shoulders in view.';
  if (feedback.frameIntervalMs !== null && feedback.frameIntervalMs > 250) return 'Camera is running slowly. Close other camera apps or tabs and try again.';
  switch (feedback.stage) {
    case 'no-body': return 'Keep both shoulders and your hands in the camera view.';
    case 'no-hands': return 'Raise your hands into the camera view.';
    case 'collecting': return 'Reading your signing… keep your hands in view.';
    case 'idle': return 'Ready for your next sign.';
    case 'uncertain': return 'No clear sign yet. Keep your hands clear and try again.';
    case 'stabilizing': return 'Reading your signing…';
    case 'held': return 'Sign received. Continue, or lower your hands before repeating it.';
    case 'recognized': return 'Sign received. Keep going, or use the signs below.';
  }
}
