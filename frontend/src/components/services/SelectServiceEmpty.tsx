// The detail pane before a service is chosen.

import { useTranslation } from "react-i18next";

import { EmptyState } from "../ui/feedback/EmptyState.tsx";

export function SelectServiceEmpty() {
  const { t } = useTranslation();
  return (
    <div className="flex h-full flex-col items-center justify-center gap-2 bg-canvas p-8">
      <EmptyState message={t("services.selectService")} />
    </div>
  );
}
