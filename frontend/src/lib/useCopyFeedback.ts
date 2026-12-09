import { useCallback, useEffect, useRef, useState } from "react";
import { copyToClipboard } from "./format";

export function useCopyFeedback<K extends string | number = string>(durationMs = 1800) {
  const [copiedKey, setCopiedKey] = useState<K | null>(null);
  const timerRef = useRef<number | null>(null);

  const clearTimer = useCallback(() => {
    if (timerRef.current !== null) {
      window.clearTimeout(timerRef.current);
      timerRef.current = null;
    }
  }, []);

  useEffect(() => clearTimer, [clearTimer]);

  const copy = useCallback(
    async (key: K, text: string): Promise<boolean> => {
      const ok = await copyToClipboard(text);
      if (!ok) return false;
      clearTimer();
      setCopiedKey(key);
      timerRef.current = window.setTimeout(() => {
        timerRef.current = null;
        setCopiedKey((prev) => (prev === key ? null : prev));
      }, durationMs);
      return true;
    },
    [clearTimer, durationMs]
  );

  const reset = useCallback(() => {
    clearTimer();
    setCopiedKey(null);
  }, [clearTimer]);

  return { copiedKey, copy, reset };
}
