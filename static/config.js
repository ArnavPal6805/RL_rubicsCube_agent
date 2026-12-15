// Where the solver API lives.
// - Served by FastAPI (local dev, or the Render service itself): same origin.
// - Served from GitHub Pages: the Render service. Update if you rename it.
window.RUBIKS_API_BASE_URL = location.hostname.endsWith("github.io")
    ? "https://rl-rubicscube-agent.onrender.com"
    : "";
