export type ToastVariant = "success" | "error" | "warning" | "info";

export function inferToastVariant(msg: string): ToastVariant {
  const lower = msg.toLowerCase();
  if (
    /\b(fail|failed|failure|error|could not|invalid|must be|do not match|rejected|blocked|unable)\b/.test(
      lower
    )
  ) {
    return "error";
  }
  if (
    /\b(paused|stopping|stopped|disconnected|warning|floor|discard|discarded)\b/.test(lower)
  ) {
    return "warning";
  }
  if (
    /\b(copied|saved|updated|connected|validated|verified|started|restarted|applied)\b/.test(lower)
  ) {
    return "success";
  }
  return "info";
}
