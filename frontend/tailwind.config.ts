import type { Config } from "tailwindcss";
import plugin from "tailwindcss/plugin";

const config: Config = {
  content: ["./src/**/*.{js,ts,jsx,tsx,mdx}"],
  theme: {
    extend: {
      colors: {
        ink: {
          950: "#F3F4F6",
          900: "#FFFFFF",
          800: "#F4F4F5",
          700: "#E4E4E7",
          600: "#D4D4D8",
          line: "#E5E7EB",
        },
        paper: {
          DEFAULT: "#FFFFFF",
          card: "#FFFFFF",
          line: "#E5E7EB",
        },
        signal: {
          DEFAULT: "#71717A",
          deep: "#52525B",
        },
        mist: "#71717A",
        ok: "#8BA27B",
      },
      fontFamily: {
        sans: ["var(--font-geist-sans)", "system-ui", "sans-serif"],
        mono: ["var(--font-geist-mono)", "ui-monospace", "monospace"],
      },
    },
  },
  plugins: [
    // roomy: the nearest size container (the chat composer) has room for all its controls in one row.
    plugin(({ addVariant }) => addVariant("roomy", "@container (min-width: 840px)")),
  ],
};

export default config;
