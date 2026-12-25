// The further model names a service answers to, each with the request
// fields it sets.

import { useTranslation } from "react-i18next";

import type { ServiceDetail } from "../../../api/client.ts";
import { FactList } from "../../ui/data/FactList.tsx";
import { CopyButton } from "../../ui/feedback/CopyButton.tsx";
import { Panel } from "../../ui/layout/Panel.tsx";
import { UnlistedMark } from "../UnlistedMark.tsx";

export function AliasesPanel({
  detail,
}: {
  readonly detail: Pick<ServiceDetail, "aliases" | "openai_compat">;
}) {
  const { t } = useTranslation();
  const aliases = detail.aliases ?? [];
  if (aliases.length === 0) return null;
  return (
    <Panel heading={t("serviceDetail.aliases")}>
      <ul className="flex flex-col gap-2">
        {aliases.map((alias) => (
          <li key={alias.name} className="flex flex-col gap-1">
            <div className="flex items-center gap-1.5">
              <span className="min-w-0 font-mono text-sm wrap-anywhere text-ink">
                {alias.name}
              </span>
              <CopyButton value={alias.name} />
              <UnlistedMark
                service={{
                  openai_compat: detail.openai_compat,
                  listed: alias.listed,
                }}
              />
            </div>
            {alias.set_params && (
              <FactList
                className="pl-4 text-xs"
                facts={Object.entries(alias.set_params).map(
                  ([field, value]) => ({
                    label: <span className="font-mono">{field}</span>,
                    value: JSON.stringify(value),
                    mono: true,
                  }),
                )}
              />
            )}
          </li>
        ))}
      </ul>
    </Panel>
  );
}
