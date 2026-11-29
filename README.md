<div align="center">
<img width="1200" height="475" alt="GHBanner" src="https://ai.google.dev/static/site-assets/images/share-ais-513315318.png" />
</div>

# Run and deploy your AI Studio app

This contains everything you need to run your app locally.

View your app in AI Studio: https://ai.studio/apps/e447639f-9fba-4130-a28f-0cc3542149d6

## Run Locally

**Prerequisites:**  Node.js


1. Install dependencies:
   `npm install`
2. Set the `GEMINI_API_KEY` in [.env.local](.env.local) to your Gemini API key
3. Run the app:
   `npm run dev`

## NEXA — nuevo intérprete virtual 3D

Consulta [la guía de integración, instalación y limitaciones](docs/NEXA.md). Para probar el personaje sin backend, ejecuta `npm exec vite -- --host 127.0.0.1` después de instalar dependencias y abre `http://localhost:5173/?demo=nexa`. Las pruebas locales están en `docs/NEXA_TEST_RESULTS.txt` y se pueden repetir con `npm run test:nexa`.
