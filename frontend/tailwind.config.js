/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        background: "#FAF9F7",
        surface: "#FFFFFF",
        primary: {
          DEFAULT: "#800020",
          hover: "#650018",
          light: "#FDF2F4",
          subtle: "#F9ECEF",
          border: "#EAD0D6"
        },
        text: {
          DEFAULT: "#292524",
          secondary: "#78716C",
          muted: "#A8A29E"
        },
        border: {
          DEFAULT: "#E7E5E4",
          light: "#F5F5F4",
          dark: "#D6D3D1"
        },
        success: "#15803D",
        error: "#DC2626"
      },
      fontFamily: {
        sans: ['"Plus Jakarta Sans"', 'system-ui', '-apple-system', 'BlinkMacSystemFont', '"Segoe UI"', 'Roboto', 'sans-serif'],
        mono: ['"JetBrains Mono"', 'ui-monospace', 'SFMono-Regular', 'Menlo', 'Monaco', 'Consolas', 'monospace']
      },
      boxShadow: {
        subtle: '0 1px 2px 0 rgba(0, 0, 0, 0.04)',
        card: '0 2px 8px -2px rgba(41, 37, 36, 0.05), 0 1px 3px -1px rgba(41, 37, 36, 0.04)',
        elevated: '0 8px 24px -4px rgba(41, 37, 36, 0.08), 0 2px 6px -2px rgba(41, 37, 36, 0.04)',
        burgundy: '0 4px 14px 0 rgba(128, 0, 32, 0.25)'
      }
    },
  },
  plugins: [],
}
