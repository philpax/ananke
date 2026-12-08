// Services: the list on the left, the selected service on the right. One
// element serves both `/` and `/services/:name`, so the list keeps its
// scroll and search while services are opened.
//
// Below `lg` the URL alone decides which pane shows: the list at `/`, the
// detail at a service, so Back works with no state to resync. From `lg` up
// both show, the list resizable and hideable. The nav rail is a fixed width
// from `md`, so the window breakpoint is a faithful stand-in for the room
// the panes have; inside them, layout follows container queries.

import { useRef, type CSSProperties } from "react";
import { useTranslation } from "react-i18next";
import { useLocation } from "react-router-dom";

import { useServices } from "../../api/hooks.ts";
import { Button } from "../ui/button/Button.tsx";
import { ButtonLink } from "../ui/button/ButtonLink.tsx";
import { cn } from "../ui/cn.ts";
import { PageHeader } from "../ui/layout/PageHeader.tsx";
import { rangeSearch } from "../ui/form/timeRange.ts";
import { serviceFromPath } from "../layout/nav/navigation.ts";
import { SelectServiceEmpty } from "./SelectServiceEmpty.tsx";
import { ServiceDetail } from "./detail/ServiceDetail.tsx";
import { ServiceList } from "./list/ServiceList.tsx";
import { ListSeparator } from "./pane/ListSeparator.tsx";
import { useListPane } from "./pane/useListPane.ts";

export function ServicesView() {
  const { t } = useTranslation();
  const { pathname, search } = useLocation();
  const selected = serviceFromPath(pathname);
  const services = useServices();
  const pane = useListPane();
  const browse = () => pane.setHidden(false);
  // Hiding the list unmounts the control that hid it, so focus lands on the
  // header toggle that brings it back instead of falling to the body.
  const toggleRef = useRef<HTMLButtonElement>(null);
  const hide = () => {
    pane.setHidden(true);
    toggleRef.current?.focus();
  };
  // The stored width reaches CSS as a property, so the 50% cap and the
  // bounds stay in the stylesheet and nothing measures the container.
  const listStyle: CSSProperties & Record<"--list-w", string> = {
    "--list-w": `${pane.width}px`,
  };

  return (
    <div className="flex h-full min-h-0 flex-col">
      <PageHeader
        title={t("services.title")}
        leading={
          <Button
            ref={toggleRef}
            tone="quiet"
            size="icon-sm"
            icon={pane.hidden ? "browse" : "hide"}
            aria-label={
              pane.hidden ? t("services.list.show") : t("services.list.hide")
            }
            title={
              pane.hidden ? t("services.list.show") : t("services.list.hide")
            }
            onClick={pane.hidden ? browse : hide}
            className="max-lg:hidden"
          />
        }
        actions={
          selected !== undefined ? (
            <ButtonLink
              to={`/${rangeSearch(search)}`}
              tone="neutral"
              icon="back"
              className="lg:hidden"
            >
              {t("services.detail.allServices")}
            </ButtonLink>
          ) : undefined
        }
      />
      <div className="flex min-h-0 flex-1">
        <section
          id={LIST_ID}
          aria-label={t("services.title")}
          style={listStyle}
          className={cn(
            "@container/list relative flex min-h-0 flex-col border-r border-line-strong bg-list max-lg:w-full lg:w-[clamp(15rem,var(--list-w),min(37.5rem,50%))] lg:shrink-0",
            selected !== undefined && "max-lg:hidden",
            pane.hidden && "lg:hidden",
          )}
        >
          <ServiceList selected={selected} />
          {!pane.hidden && (
            <ListSeparator
              width={pane.width}
              controls={LIST_ID}
              onResize={pane.setWidth}
              onHide={hide}
            />
          )}
        </section>
        <div
          className={cn(
            "min-h-0 min-w-0 flex-1",
            selected === undefined && "max-lg:hidden",
          )}
        >
          {selected !== undefined ? (
            <ServiceDetail
              key={selected}
              name={selected}
              summary={services.data?.find((s) => s.name === selected)}
            />
          ) : (
            <SelectServiceEmpty />
          )}
        </div>
      </div>
    </div>
  );
}

const LIST_ID = "services-list";
