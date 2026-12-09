(() => {
  // Public URL prefix behind Apache (demo.stratbeans.com/lp-recommendation/)
  const BASE = "/lp-recommendation";

  const page1 = document.getElementById("page1");
  const page2 = document.getElementById("page2");
  const roleGroups = document.getElementById("roleGroups");
  const modelHint = document.getElementById("modelHint");
  const createUserBtn = document.getElementById("createUserBtn");
  const cancelCreateUserBtn = document.getElementById("cancelCreateUserBtn");
  const newUserPanel = document.getElementById("newUserPanel");
  const newUserForm = document.getElementById("newUserForm");
  const sessionUserIdInput = document.getElementById("sessionUserId");
  const nextSessionUserIdChip = document.getElementById("nextSessionUserId");
  const designationSelect = document.getElementById("designationSelect");

  let currentUserId = null;
  let currentUserMode = "showcase";
  let currentRole = null;
  let baselineCompleted = [];
  let completedIds = [];
  let designations = [];
  const sessionUsers = [];

  async function api(path, options) {
    const res = await fetch(BASE + path, {
      headers: { "Content-Type": "application/json" },
      ...options,
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(data.error || `Request failed (${res.status})`);
    }
    return data;
  }

  function showPage(which) {
    page1.classList.toggle("hidden", which !== 1);
    page2.classList.toggle("hidden", which !== 2);
  }

  function todayStamp() {
    const now = new Date();
    const year = String(now.getFullYear());
    const month = String(now.getMonth() + 1).padStart(2, "0");
    const day = String(now.getDate()).padStart(2, "0");
    return `${year}${month}${day}`;
  }

  function nextSessionUserId() {
    const countForToday = sessionUsers.filter((user) => user.date === todayStamp()).length + 1;
    return `user${todayStamp()}${String(countForToday).padStart(2, "0")}`;
  }

  function refreshSessionUserId() {
    const nextId = nextSessionUserId();
    sessionUserIdInput.value = nextId;
    nextSessionUserIdChip.textContent = nextId;
  }

  function toggleNewUserPanel(show) {
    newUserPanel.classList.toggle("hidden", !show);
    if (show) {
      refreshSessionUserId();
    }
  }

  function renderDesignationOptions() {
    designationSelect.innerHTML =
      `<option value="">Select designation</option>` +
      designations
        .map((designation) => `<option value="${escapeHtml(designation)}">${escapeHtml(designation)}</option>`)
        .join("");
  }

  function bucketClass(bucket) {
    if (bucket === "not_started" || bucket === "partial" || bucket === "completed_heavy") {
      return bucket;
    }
    return "partial";
  }

  function renderUsers(payload) {
    roleGroups.innerHTML = "";
    (payload.roles || []).forEach((group) => {
      const card = document.createElement("article");
      card.className = "role-card";
      card.innerHTML = `<h3>${escapeHtml(group.role)}</h3>`;
      const row = document.createElement("div");
      row.className = "user-row";

      group.users.forEach((user) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "user-card";
        btn.innerHTML = `
          <span class="bucket ${bucketClass(user.bucket)}">${escapeHtml(user.bucket_label)}</span>
          <strong>User ${user.user_id}</strong>
          <p class="counts">${user.completed_count} completed · ${user.assigned_count} assigned</p>
        `;
        btn.addEventListener("click", () => openUser(user.user_id));
        row.appendChild(btn);
      });

      card.appendChild(row);
      roleGroups.appendChild(card);
    });
  }

  function escapeHtml(value) {
    return String(value ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;");
  }

  function formatPct(value) {
    if (value == null || Number.isNaN(Number(value))) return "—";
    return `${Math.round(Number(value) * 100)}%`;
  }

  function formatScore(value) {
    if (value == null || Number.isNaN(Number(value))) return "—";
    return Number(value).toFixed(2);
  }

  function isCfRecommendation(rec) {
    return (
      rec.similarity_score != null ||
      rec.due_soon_score != null ||
      rec.role_completion_score != null ||
      rec.rule === "cf_due_sim_role" ||
      rec.source === "cf_rank" ||
      rec.source === "continue"
    );
  }

  function recommendationMeta(rec) {
    if (isCfRecommendation(rec)) {
      const bits = [
        `ID ${rec.training_id}`,
        `completion sim ${formatScore(rec.completion_similarity_score)}`,
        `object sim ${formatScore(rec.object_type_similarity_score)}`,
        `total sim ${formatScore(rec.similarity_score)}`,
        `due-soon ${formatScore(rec.due_soon_score)}`,
        `role rate ${formatPct(rec.role_completion_score)}`,
      ];
      if (rec.end_date) bits.push(`due ${rec.end_date}`);
      if (rec.source === "continue") bits.push("in progress");
      if (rec.score != null) bits.push(`score ${formatScore(rec.score)}`);
      return bits.join(" · ");
    }

    const conf =
      rec.confidence == null ? "—" : `${Math.round(rec.confidence * 100)}%`;
    const lift = rec.lift == null ? "—" : `${Number(rec.lift).toFixed(1)}x`;
    return `ID ${rec.training_id} · confidence ${conf} · lift ${lift}`;
  }

  function renderRecommendations(recs) {
    const root = document.getElementById("recommendations");
    if (!recs || !recs.length) {
      root.innerHTML = `<p class="empty">No recommendations for the current completed set.</p>`;
      return;
    }

    root.innerHTML = recs
      .map((rec) => {
        return `
          <article class="rec-item">
            <div>
              <p class="rec-title">${escapeHtml(rec.training_name || `Training ${rec.training_id}`)}</p>
              <p class="reason">${escapeHtml(rec.reason || "")}</p>
              <p class="scores">${escapeHtml(recommendationMeta(rec))}</p>
            </div>
            <button type="button" class="action primary" data-complete="${rec.training_id}">
              Complete
            </button>
          </article>
        `;
      })
      .join("");

    root.querySelectorAll("[data-complete]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const tid = Number(btn.getAttribute("data-complete"));
        completeTraining(tid);
      });
    });
  }

  function renderAssigned(list) {
    const root = document.getElementById("assigned");
    if (!list || !list.length) {
      root.innerHTML = `<p class="empty">No assigned trainings for this user.</p>`;
      return;
    }

    const sorted = [...list].sort((a, b) => {
      const order = { completed: 0, in_progress: 1, not_started: 2 };
      return (order[a.status_label] ?? 9) - (order[b.status_label] ?? 9);
    });

    root.innerHTML = sorted
      .map((item) => {
        const simulated = item.simulated ? " simulated" : "";
        const canComplete = item.status_label !== "completed";
        return `
          <div class="train-item">
            <div>
              <div class="name">${escapeHtml(item.training_name || `Training ${item.training_id}`)}</div>
              <div class="counts">ID ${item.training_id}</div>
            </div>
            <div style="display:flex;gap:8px;align-items:center;">
              <span class="status ${item.status_label}${simulated}">${escapeHtml(item.status_label)}${item.simulated ? " · sim" : ""}</span>
              ${
                canComplete
                  ? `<button type="button" class="action" data-assign-complete="${item.training_id}">Complete</button>`
                  : ""
              }
            </div>
          </div>
        `;
      })
      .join("");

    root.querySelectorAll("[data-assign-complete]").forEach((btn) => {
      btn.addEventListener("click", () => {
        completeTraining(Number(btn.getAttribute("data-assign-complete")));
      });
    });
  }

  function renderTop(elId, list) {
    const root = document.getElementById(elId);
    if (!list || !list.length) {
      root.innerHTML = `<p class="empty">No data.</p>`;
      return;
    }
    root.innerHTML = list
      .map(
        (item) => `
      <div class="train-item">
        <div>
          <div class="name">${escapeHtml(item.training_name || `Training ${item.training_id}`)}</div>
          <div class="counts">ID ${item.training_id}</div>
        </div>
        <span class="counts">${item.count ?? ""} completes</span>
      </div>`
      )
      .join("");
  }

  function paintDetail(data) {
    const user = data.user || {
      user_id: data.user_id,
      role: data.role,
      bucket_label: "",
      completed_count: (data.completed_training_ids || []).length,
      assigned_count: (data.assigned_trainings || []).length,
    };

    document.getElementById("userTitle").textContent =
      `User ${user.user_id} · ${user.role}`;
    document.getElementById("userMeta").textContent =
      `${user.bucket_label || (currentUserMode === "session" ? "Session user" : "Showcase")} · ` +
      `${(data.completed_training_ids || []).length} completed in simulation · ` +
      `${(data.assigned_trainings || []).length} assigned`;

    const simChip = document.getElementById("simChip");
    if (simChip) {
      const caseLabel = data.case || data.reasons_mode || "live";
      const ranker =
        data.model_type === "item_item_cf" || data.reasons_mode === "cf_hybrid"
          ? "CF"
          : "rules";
      simChip.textContent = `${ranker} · ${caseLabel}`;
    }

    renderRecommendations(data.recommendations || []);
    renderAssigned(data.assigned_trainings || []);
    renderTop("topRole", data.top_for_role || []);
    renderTop("topOverall", data.top_overall || []);
  }

  async function openUser(userId) {
    currentUserId = userId;
    currentUserMode = "showcase";
    currentRole = null;
    showPage(2);
    document.getElementById("recommendations").innerHTML =
      `<p class="empty">Loading…</p>`;
    try {
      const data = await api(`/api/playground/users/${userId}`);
      baselineCompleted = [...(data.completed_training_ids || [])];
      completedIds = [...baselineCompleted];
      paintDetail(data);
    } catch (err) {
      document.getElementById("recommendations").innerHTML =
        `<div class="error">${escapeHtml(err.message)}</div>`;
    }
  }

  async function openSessionUser(userId, role) {
    currentUserId = userId;
    currentUserMode = "session";
    currentRole = role;
    baselineCompleted = [];
    completedIds = [];
    showPage(2);
    document.getElementById("recommendations").innerHTML =
      `<p class="empty">Loading…</p>`;
    try {
      const data = await api("/api/playground/session-user", {
        method: "POST",
        body: JSON.stringify({
          user_id: userId,
          role,
          completed_training_ids: [],
        }),
      });
      paintDetail(data);
    } catch (err) {
      document.getElementById("recommendations").innerHTML =
        `<div class="error">${escapeHtml(err.message)}</div>`;
    }
  }

  async function completeTraining(trainingId) {
    if (!currentUserId) return;
    if (!completedIds.includes(trainingId)) {
      completedIds = [...completedIds, trainingId];
    }
    try {
      const path =
        currentUserMode === "session"
          ? "/api/playground/session-user"
          : "/api/playground/recommend";
      const payload =
        currentUserMode === "session"
          ? {
              user_id: currentUserId,
              role: currentRole,
              completed_training_ids: completedIds,
            }
          : {
              user_id: currentUserId,
              completed_training_ids: completedIds,
            };
      const data = await api(path, {
        method: "POST",
        body: JSON.stringify(payload),
      });
      paintDetail(data);
    } catch (err) {
      document.getElementById("recommendations").innerHTML =
        `<div class="error">${escapeHtml(err.message)}</div>`;
    }
  }

  async function resetCompletions() {
    if (!currentUserId) return;
    completedIds = [...baselineCompleted];
    try {
      const path =
        currentUserMode === "session"
          ? "/api/playground/session-user"
          : "/api/playground/recommend";
      const payload =
        currentUserMode === "session"
          ? {
              user_id: currentUserId,
              role: currentRole,
              completed_training_ids: completedIds,
            }
          : {
              user_id: currentUserId,
              completed_training_ids: completedIds,
            };
      const data = await api(path, {
        method: "POST",
        body: JSON.stringify(payload),
      });
      paintDetail(data);
    } catch (err) {
      document.getElementById("recommendations").innerHTML =
        `<div class="error">${escapeHtml(err.message)}</div>`;
    }
  }

  document.getElementById("backBtn").addEventListener("click", () => {
    currentUserId = null;
    currentUserMode = "showcase";
    currentRole = null;
    showPage(1);
  });
  document.getElementById("resetBtn").addEventListener("click", resetCompletions);
  createUserBtn.addEventListener("click", () => {
    toggleNewUserPanel(true);
  });
  cancelCreateUserBtn.addEventListener("click", () => {
    toggleNewUserPanel(false);
    newUserForm.reset();
    renderDesignationOptions();
  });
  newUserForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    const userId = sessionUserIdInput.value.trim();
    const role = designationSelect.value.trim();
    if (!userId || !role) return;
    sessionUsers.push({ user_id: userId, role, date: todayStamp() });
    toggleNewUserPanel(false);
    newUserForm.reset();
    renderDesignationOptions();
    refreshSessionUserId();
    await openSessionUser(userId, role);
  });

  async function boot() {
    try {
      const health = await api("/health");
      const designationPayload = await api("/api/playground/designations");
      designations = designationPayload.designations || [];
      renderDesignationOptions();
      refreshSessionUserId();
      if (health.cf_model_loaded || health.ranker === "item_item_cf") {
        modelHint.textContent =
          `CF ranker · ${Number(health.cf_training_count || 0).toLocaleString()} trainings · ` +
          `${Number(health.cf_user_count || 0).toLocaleString()} users · ` +
          `${health.playground_users} showcase users`;
      } else {
        modelHint.textContent =
          `${Number(health.rule_count || 0).toLocaleString()} rules · ` +
          `${health.playground_users} showcase users · ` +
          `${health.designation_label || "role"} field`;
      }
      const users = await api("/api/playground/users");
      renderUsers(users);
    } catch (err) {
      modelHint.textContent = err.message;
      roleGroups.innerHTML = `<div class="error">${escapeHtml(err.message)}</div>`;
    }
  }

  boot();
})();
