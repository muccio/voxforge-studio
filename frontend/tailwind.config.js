/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      colors: {
        daw: {
          bg: "#0e1014",
          panel: "#161920",
          border: "#242936",
          blue: "#3b82f6",
          green: "#10b981",
        },
      },
    },
  },
  plugins: [],
};
