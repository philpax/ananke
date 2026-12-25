// The token limits a command service declares, in the place where a
// llama-cpp service shows the context facts read from its GGUF.

import { useTranslation } from "react-i18next";

import type { ServiceDetail } from "../../../api/client.ts";
import { FactList } from "../../ui/data/FactList.tsx";
import { Panel } from "../../ui/layout/Panel.tsx";

export function ContextLimitsPanel({
  detail,
}: {
  readonly detail: Pick<ServiceDetail, "max_input_tokens" | "max_tokens">;
}) {
  const { t } = useTranslation();
  const { max_input_tokens: input, max_tokens: output } = detail;
  if (input == null && output == null) return null;
  const tokens = (value: number) =>
    t("serviceDetail.tokensValue", { value: value.toLocaleString() });
  return (
    <Panel heading={t("serviceDetail.model")}>
      <FactList
        facts={[
          input != null && {
            label: t("serviceDetail.maxInput"),
            value: tokens(input),
            mono: true,
          },
          output != null && {
            label: t("serviceDetail.maxOutput"),
            value: tokens(output),
            mono: true,
          },
        ]}
      />
    </Panel>
  );
}
