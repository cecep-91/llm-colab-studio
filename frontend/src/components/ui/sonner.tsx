import { Toaster as Sonner, type ToasterProps } from "sonner";

export function Toaster({ theme = "system", ...props }: ToasterProps) {
  return (
    <Sonner
      theme={theme}
      position="top-right"
      offset={64}
      richColors
      closeButton
      toastOptions={{
        className: "text-xs font-sans",
      }}
      {...props}
    />
  );
}
