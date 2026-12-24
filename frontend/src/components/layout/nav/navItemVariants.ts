// Classes for one navigation item: a labelled row with an icon in the
// rail, a touch-sized tab in the narrow tab row. The active item takes
// the selected fill and an accent border. The tabs are padded just enough
// that all of them fit across 390 px, with a count on Services too, and
// share out what is left.

import { cva } from "class-variance-authority";

export const navItemVariants = cva(
  "flex shrink-0 items-center border text-sm max-md:h-touch max-md:grow max-md:justify-center max-md:gap-1 max-md:px-1 md:h-control-lg md:gap-2.5 md:px-2.5",
  {
    variants: {
      active: {
        true: "border-accent bg-selected font-semibold text-accent-text",
        false: "border-transparent text-body hover:bg-hover hover:text-ink",
      },
      /// Pushed to the bottom of the rail.
      pinned: {
        true: "md:mt-auto",
        false: "",
      },
    },
    defaultVariants: { active: false, pinned: false },
  },
);
