// Marks a service that the OpenAI API serves but leaves out of its model
// list. A service outside that API is never listed, so it gets no mark.

import { useTranslation } from "react-i18next";

import type { ServiceSummary } from "../../api/client.ts";
import { Icon } from "../ui/icon/Icon.tsx";

export function UnlistedMark({
  service,
}: {
  readonly service: Pick<ServiceSummary, "openai_compat" | "listed">;
}) {
  const { t } = useTranslation();
  if (!service.openai_compat || service.listed) return null;
  return (
    <span
      className="inline-flex shrink-0 items-center"
      title={t("services.unlistedHint")}
    >
      <Icon name="unlisted" size="3.5" className="text-soft" />
      <span className="sr-only">{t("services.unlisted")}</span>
    </span>
  );
}
