import { Toaster as Sonner, type ToasterProps } from "sonner";

export function Toaster({ theme = "system", ...props }: ToasterProps) {
  return (
    <Sonner
      theme={theme}
      // Bottom-right, lifted above Model & Scaling's sticky save bar: the top-right corner holds
      // the hero's Launch / Stop buttons, which toasts used to cover.
      position="bottom-right"
      offset={{ bottom: 88, right: 24 }}
      mobileOffset={{ bottom: 132 }}
      visibleToasts={3}
      richColors
      closeButton
      toastOptions={{
        className: "text-xs font-sans",
      }}
      {...props}
    />
  );
}
