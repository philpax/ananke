// The service detail's sticky header: name, capability chips, a description
// that adds information beyond the model path, and the lifecycle actions,
// with any failure shown under them.

import { useTranslation } from "react-i18next";

import type {
  DisableReason,
  ServiceDetail,
  ServiceStateKind,
  ServiceSummary,
} from "../../../api/client.ts";
import { Button } from "../../ui/button/Button.tsx";
import { ButtonLink } from "../../ui/button/ButtonLink.tsx";
import { CopyButton } from "../../ui/feedback/CopyButton.tsx";
import { Message } from "../../ui/feedback/Message.tsx";
import { Icon } from "../../ui/icon/Icon.tsx";
import { UnlistedMark } from "../UnlistedMark.tsx";
import { availableActions, canChat, serviceOpenUrl } from "./serviceActions.ts";
import { useServiceAction } from "./useServiceAction.ts";

/// What the header needs; the detail supplies it once loaded, the list's
/// summary before then, so the state never blanks while the detail loads.
export type HeaderService = Pick<
  ServiceSummary,
  "name" | "port" | "openai_compat" | "listed" | "modality" | "description"
> & {
  readonly state: ServiceStateKind;
  readonly disabled_reason?: DisableReason | null;
  readonly has_mmproj?: boolean | null;
  /// Present once the detail loads; lets the header judge whether the
  /// description merely repeats the model path.
  readonly model_info?: ServiceDetail["model_info"];
  readonly command?: ServiceDetail["command"];
};

/// The toolbar packs its controls tighter around their labels than the
/// shared button padding does.
const TOOLBAR_PADDING = "px-1.5";

export function DetailHeader({
  service,
  titleId,
}: {
  readonly service: HeaderService;
  readonly titleId: string;
}) {
  const { t } = useTranslation();
  const action = useServiceAction(service.name);
  const actions = availableActions(service.state);
  const chattable = canChat(service);

  return (
    <header className="sticky top-0 z-10 flex flex-col gap-2 border-b border-line-strong bg-detail px-4 py-3">
      <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
        <h1
          id={titleId}
          className="min-w-0 font-mono text-lg font-semibold wrap-anywhere text-ink"
        >
          {service.name}
        </h1>
        <CopyButton value={service.name} />
        {service.has_mmproj && (
          <span className="inline-flex items-center" title="vision">
            <Icon name="eye" size="3.5" className="text-vision" />
            <span className="sr-only">vision</span>
          </span>
        )}
        {service.modality === "embedding" && (
          <span className="inline-flex items-center" title="embedding">
            <Icon name="scatter" size="3.5" className="text-embedding" />
            <span className="sr-only">embedding</span>
          </span>
        )}
        <UnlistedMark service={service} />
      </div>
      {typeof service.description === "string" &&
        ![
          service.name,
          service.model_info?.model_name,
          service.model_info?.file_name,
          service.command?.upstream_model,
        ].includes(service.description) && (
          <p className="truncate text-sm text-soft" title={service.description}>
            {service.description}
          </p>
        )}
      <div className="flex flex-col gap-2 lg:flex-row lg:flex-wrap lg:items-center">
        <div className="flex flex-wrap gap-2 lg:contents">
          {actions.toggle === "start" && (
            <Button
              tone="start"
              icon="start"
              disabled={action.pending}
              onClick={() => action.run("start")}
              className={`${TOOLBAR_PADDING} max-lg:flex-1`}
            >
              {t("services.actions.start")}
            </Button>
          )}
          {actions.toggle === "stop" && (
            <Button
              tone="stop"
              icon="stop"
              disabled={action.pending}
              onClick={() => action.run("stop")}
              className={`${TOOLBAR_PADDING} max-lg:flex-1`}
            >
              {t("services.actions.stop")}
            </Button>
          )}
          {actions.restart && (
            <Button
              icon="restart"
              disabled={action.pending}
              onClick={() => action.run("restart")}
              className={`${TOOLBAR_PADDING} max-lg:flex-1`}
            >
              {t("services.actions.restart")}
            </Button>
          )}
          <Button
            icon={actions.power === "enable" ? "power" : "disable"}
            disabled={action.pending}
            onClick={() => action.run(actions.power)}
            className={`${TOOLBAR_PADDING} max-lg:flex-1`}
          >
            {t(`services.actions.${actions.power}`)}
          </Button>
        </div>
        <span className="ml-auto shrink-0 text-sm text-muted max-lg:hidden">
          {t("serviceDetail.services")}
        </span>
        <div className="flex flex-wrap gap-2 lg:contents">
          <ButtonLink
            href={serviceOpenUrl(window.location, service.port)}
            external
            icon="open"
            className={`${TOOLBAR_PADDING} max-lg:flex-1`}
          >
            {t("services.detail.open")}
          </ButtonLink>
          {chattable ? (
            <ButtonLink
              icon="chat"
              to={`/chat?model=${encodeURIComponent(service.name)}`}
              className={`${TOOLBAR_PADDING} max-lg:flex-1`}
            >
              {t("serviceDetail.chat")}
            </ButtonLink>
          ) : (
            <Button
              icon="chat"
              disabled
              title={chatBlockedReason(service, t)}
              className={`${TOOLBAR_PADDING} max-lg:flex-1`}
            >
              {t("serviceDetail.chat")}
              <span className="sr-only">{chatBlockedReason(service, t)}</span>
            </Button>
          )}
        </div>
      </div>
      {action.error && (
        <Message kind="error" text={action.error} className="py-0" />
      )}
    </header>
  );
}

function chatBlockedReason(
  service: HeaderService,
  t: (key: string) => string,
): string {
  if (!service.openai_compat) return t("services.detail.chatNotOpenai");
  if (service.modality === "embedding")
    return t("services.detail.chatEmbedding");
  return t("services.detail.chatDisabled");
}
