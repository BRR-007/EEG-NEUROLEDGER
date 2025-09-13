const API_URL = "http://localhost:5000"; // or your FastAPI port
const fileInput = document.getElementById("fileInput");
const uploadBtn = document.getElementById("uploadBtn");
const statusEl = document.getElementById("backend-status");
const spinner = document.getElementById("spinner");
const resultBox = document.getElementById("resultBox");
const predLabel = document.getElementById("predLabel");
const probList = document.getElementById("probList");
const txHashEl = document.getElementById("txHash");

// Enable button only when file selected
fileInput.addEventListener("change", () => {
  uploadBtn.disabled = !fileInput.files.length;
});

// Health check
async function checkHealth() {
  try {
    const r = await fetch(API_URL + "/health");
    const j = await r.json();
    statusEl.textContent = j.status === "ok" ? "OK" : "unavailable";
  } catch {
    statusEl.textContent = "offline";
  }
}
checkHealth();

// Upload & Predict
uploadBtn.addEventListener("click", async () => {
  if (!fileInput.files.length) return;
  const f = fileInput.files[0];

  spinner.classList.remove("hidden");
  resultBox.classList.add("hidden");
  predLabel.textContent = "Predicted: —";
  probList.innerHTML = "";
  txHashEl.textContent = "—";

  const form = new FormData();
  form.append("file", f);

  try {
    const res = await fetch(API_URL + "/predict", { method: "POST", body: form });
    if (!res.ok) {
      const err = await res.json().catch(()=>null);
      throw new Error(err?.error || "Server error");
    }
    const data = await res.json();

    // Prediction
    predLabel.textContent = `Predicted: ${data.pred_label_name || data.pred_label} (${data.pred_label})`;
    
    // Probabilities
    probList.innerHTML = "";
    const entries = Object.entries(data.probabilities || {}).sort((a,b)=>b[1]-a[1]);
    for (const [name, val] of entries) {
      const row = document.createElement("div");
      row.className = "mb-2";
      row.innerHTML = `
        <div class="flex justify-between text-sm mb-1 text-gray-200"><div>${name}</div><div>${(val*100).toFixed(1)}%</div></div>
        <div class="prob-bar"><div class="fill" style="width:${(val*100).toFixed(2)}%"></div></div>
      `;
      probList.appendChild(row);
    }

    // Transaction hash
    txHashEl.textContent = data.tx_hash || "—";
    resultBox.classList.remove("hidden");
  } catch (err) {
    alert("Prediction failed: " + err.message);
  } finally {
    spinner.classList.add("hidden");
  }
});
