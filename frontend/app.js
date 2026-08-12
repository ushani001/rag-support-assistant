const messagesEl = document.getElementById("messages");
const formEl = document.getElementById("chat-form");
const inputEl = document.getElementById("chat-input");

function addMessage(role, text) {
  const el = document.createElement("div");
  el.className = `message ${role}`;
  el.textContent = text;
  messagesEl.appendChild(el);
  el.scrollIntoView({ behavior: "smooth", block: "end" });
  return el;
}

function renderCitations(container, citations) {
  if (!citations || citations.length === 0) return;

  const wrap = document.createElement("div");
  wrap.className = "citations";

  const label = document.createElement("div");
  label.textContent = "Sources:";
  wrap.appendChild(label);

  const list = document.createElement("ol");
  const seen = new Set();
  for (const c of citations) {
    const key = `${c.source_file}::${c.section_heading}`;
    if (seen.has(key)) continue;
    seen.add(key);
    const li = document.createElement("li");
    li.textContent = `${c.source_file} — ${c.section_heading}`;
    list.appendChild(li);
  }
  wrap.appendChild(list);
  container.appendChild(wrap);
}

formEl.addEventListener("submit", async (event) => {
  event.preventDefault();
  const question = inputEl.value.trim();
  if (!question) return;

  addMessage("user", question);
  inputEl.value = "";
  inputEl.disabled = true;

  const pending = addMessage("assistant", "Thinking…");

  try {
    const response = await fetch("/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: question }),
    });

    if (!response.ok) {
      throw new Error(`Request failed: ${response.status}`);
    }

    const data = await response.json();
    pending.textContent = data.answer;
    renderCitations(pending, data.citations);
  } catch (err) {
    pending.textContent = "Something went wrong reaching the assistant. Please try again.";
    console.error(err);
  } finally {
    inputEl.disabled = false;
    inputEl.focus();
  }
});
