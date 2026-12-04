/** Configurazione Tailwind della plancia (stessi token della versione CDN). */
module.exports = {
  content: ["../static/index.html"],
  theme: {
    extend: {
      colors: {
        paper: '#FAF9F5',
        stoneBg: '#F3F2EE',
        borderLine: '#E2E0D8',
        charcoal: '#141413',
        charcoalHover: '#2C2C2A',
        slateMuted: '#6E6D68',
        clinicalRed: '#D92D20',
        clinicalRedBg: '#FEF3F2',
        clinicalRedBorder: '#FECDCA',
      },
      fontFamily: {
        sans: ['Inter', 'sans-serif'],
        serif: ['Newsreader', 'Georgia', 'serif'],
        mono: ['JetBrains Mono', 'monospace'],
      }
    }
  }
}
