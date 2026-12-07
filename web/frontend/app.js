const setupSection = document.querySelector("#setup");
const gameSection = document.querySelector("#game");
const newGameForm = document.querySelector("#new-game-form");
const newGameButton = document.querySelector("#new-game-button");
const opponentSelect = document.querySelector("#opponent");
const gameStatus = document.querySelector("#game-status");
const opponents = document.querySelector("#opponents");
const humanSeat = document.querySelector("#human-seat");
const currentTrick = document.querySelector("#current-trick");
const trickOwner = document.querySelector("#trick-owner");
const tableMessage = document.querySelector("#table-message");
const legalActions = document.querySelector("#legal-actions");
const openingNote = document.querySelector("#opening-note");
const historyList = document.querySelector("#history");
const result = document.querySelector("#result");
const errorMessage = document.querySelector("#error-message");
const globalError = document.querySelector("#global-error");

let game = null;
let busy = false;
let pollTimer = null;
let polling = false;

const rankNames = {
  "2": "2",
  "3": "3",
  "4": "4",
  "5": "5",
  "6": "6",
  "7": "7",
  "8": "8",
  "9": "9",
  T: "10",
  J: "jack",
  Q: "queen",
  K: "king",
  A: "ace",
};

const suitNames = {
  S: "spades",
  C: "clubs",
  D: "diamonds",
  H: "hearts",
};

const suitSymbols = {
  S: "♠",
  C: "♣",
  D: "♦",
  H: "♥",
};

const rankOrder = {
  "3": 0,
  "4": 1,
  "5": 2,
  "6": 3,
  "7": 4,
  "8": 5,
  "9": 6,
  T: 7,
  J: 8,
  Q: 9,
  K: 10,
  A: 11,
  "2": 12,
};

const suitOrder = { S: 0, C: 1, D: 2, H: 3 };

async function request(path, options = {}) {
  const response = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  const data = await response.json();
  if (!response.ok) {
    throw new Error(data.error || `Request failed (${response.status})`);
  }
  return data;
}

function cardAsset(card) {
  if (typeof card !== "string" || card.length < 2) {
    return null;
  }
  const rank = card.slice(0, -1);
  const suit = card.slice(-1);
  if (!rankNames[rank] || !suitNames[suit]) {
    return null;
  }
  return `/cards/English_pattern_${rankNames[rank]}_of_${suitNames[suit]}.svg`;
}

function cardLabel(card) {
  if (typeof card !== "string" || card.length < 2) {
    return card;
  }
  const rank = card.slice(0, -1);
  const suit = card.slice(-1);
  const displayRank = rankNames[rank] && rankNames[rank].length === 1
    ? rankNames[rank]
    : rankNames[rank] === "10" ? "10" : rank;
  return `${displayRank}${suitSymbols[suit] || suit}`;
}

function actionLabel(action) {
  if (action === "PASS") {
    return "Pass";
  }
  if (!action.includes(":")) {
    return cardLabel(action);
  }
  const separator = action.indexOf(":");
  const kind = action.slice(0, separator);
  const value = action.slice(separator + 1);
  if ((kind === "PAIR" || kind === "TRIPLE") && value.includes(":")) {
    const [rank, suits] = value.split(":", 2);
    return `${kind === "PAIR" ? "Pair" : "Triple"}: ${
      [...suits].map((suit) => cardLabel(`${rank}${suit}`)).join(" + ")
    }`;
  }
  if (kind === "BOMB") {
    return `Bomb: ${cardLabel(`${value}S`).slice(0, -1)}`;
  }
  if (kind === "STRAIGHT" || kind === "DOUBLE") {
    const [rank, length] = value.split("-");
    const start = cardLabel(`${rank}S`).slice(0, -1);
    return `${kind === "STRAIGHT" ? "Straight" : "Consecutive pairs"}: ${start}, ${length} ranks`;
  }
  return action;
}

function renderCards(container, cards, className = "") {
  container.replaceChildren();
  container.className = `card-row ${className}`.trim();
  if (!cards.length) {
    const empty = document.createElement("span");
    empty.className = "empty-trick";
    empty.textContent = "No cards on the table";
    container.append(empty);
    return;
  }
  for (const card of cards) {
    const src = cardAsset(card);
    if (!src) {
      continue;
    }
    const image = document.createElement("img");
    image.className = "playing-card";
    image.src = src;
    image.alt = cardLabel(card);
    image.loading = "lazy";
    container.append(image);
  }
}

function sortHand(cards) {
  return [...cards].sort((left, right) => {
    const rankDifference =
      rankOrder[left.slice(0, -1)] - rankOrder[right.slice(0, -1)];
    return rankDifference || suitOrder[left.slice(-1)] - suitOrder[right.slice(-1)];
  });
}

function seatElement(player, count, isCurrent, isHuman = false) {
  const seat = document.createElement("div");
  seat.className = `seat-card${isCurrent ? " active" : ""}`;
  const title = document.createElement("div");
  title.className = "seat-title";
  const dot = document.createElement("span");
  dot.className = "seat-dot";
  const name = document.createElement("span");
  name.textContent = `Player ${player + 1}${isHuman ? " · You" : ""}`;
  title.append(dot, name);
  const cards = document.createElement("div");
  cards.className = "seat-count";
  cards.textContent = `${count} ${count === 1 ? "card" : "cards"}`;
  seat.append(title, cards);
  return seat;
}

function renderHistory(entries) {
  historyList.replaceChildren();
  for (const entry of [...entries].reverse()) {
    const item = document.createElement("li");
    item.textContent = `Player ${entry.player + 1}: ${actionLabel(entry.action)}`;
    historyList.append(item);
  }
}

function renderGame(nextGame) {
  stopPolling();
  game = nextGame;
  setupSection.hidden = true;
  gameSection.hidden = false;
  errorMessage.hidden = true;
  globalError.hidden = true;

  const active = game.status === "active";
  gameStatus.textContent = active
    ? game.your_turn ? "Your turn" : `Player ${game.current_player + 1} is thinking…`
    : "Hand complete";
  opponents.replaceChildren();
  for (const player of [1, 2, 3]) {
    opponents.append(
      seatElement(
        player,
        game.num_cards[player],
        active && game.current_player === player,
      ),
    );
  }
  humanSeat.replaceChildren(
    seatElement(
      0,
      game.num_cards[0],
      active && game.current_player === 0,
      true,
    ),
  );
  const handArea = document.createElement("div");
  handArea.className = "human-hand";
  const handLabel = document.createElement("p");
  handLabel.className = "eyebrow";
  handLabel.textContent = "Your hand";
  handArea.append(handLabel);
  const handCards = document.createElement("div");
  renderCards(handCards, sortHand(game.hand), "hand-cards");
  handArea.append(handCards);
  humanSeat.append(handArea);
  renderCards(currentTrick, game.current_trick, "trick-cards");
  const trickLeader = game.current_trick.length
    ? game.last_player
    : game.current_player;
  trickOwner.textContent = trickLeader === 0
    ? game.current_trick.length ? "You played" : "You lead"
    : game.current_trick.length
      ? `Player ${trickLeader + 1} played`
      : `Player ${trickLeader + 1} leads`;
  tableMessage.textContent = game.current_trick.length
    ? `${game.current_trick.length} card${game.current_trick.length === 1 ? "" : "s"} in the current play`
    : "The trick is open";

  openingNote.hidden = !game.must_include_three_spades;
  legalActions.replaceChildren();
  if (active && game.your_turn) {
    for (const action of game.legal_actions) {
      const button = document.createElement("button");
      button.type = "button";
      button.className = `action-button${action === "PASS" ? " pass" : ""}`;
      button.textContent = actionLabel(action);
      button.disabled = busy;
      button.addEventListener("click", () => submitAction(action));
      legalActions.append(button);
    }
  } else if (active) {
    const waiting = document.createElement("p");
    waiting.className = "waiting";
    waiting.textContent = "The agents are playing their turns…";
    legalActions.append(waiting);
  }

  result.hidden = active;
  if (!active) {
    result.textContent = game.winner === 0
      ? "You won!"
      : `Player ${(game.winner ?? -1) + 1} won.`;
  }
  renderHistory(game.history);
  if (active && !game.your_turn) {
    const delay = Math.max(0, Number(game.next_agent_action_in || 0));
    pollTimer = setTimeout(pollGame, delay * 1000 + 25);
  }
}

async function startGame(event) {
  if (event) {
    event.preventDefault();
  }
  stopPolling();
  setBusy(true);
  globalError.hidden = true;
  try {
    const nextGame = await request("/api/games", {
      method: "POST",
      body: JSON.stringify({ opponent: opponentSelect.value }),
    });
    renderGame(nextGame);
  } catch (error) {
    showGlobalError(error.message);
  } finally {
    setBusy(false);
    if (game) {
      renderGame(game);
    }
  }
}

function showSetup() {
  stopPolling();
  game = null;
  gameSection.hidden = true;
  setupSection.hidden = false;
  errorMessage.hidden = true;
  globalError.hidden = true;
}

async function submitAction(action) {
  if (!game || busy) {
    return;
  }
  stopPolling();
  setBusy(true);
  errorMessage.hidden = true;
  renderGame({ ...game, your_turn: false, legal_actions: [] });
  try {
    const nextGame = await request(`/api/games/${game.game_id}/actions`, {
      method: "POST",
      body: JSON.stringify({ action }),
    });
    renderGame(nextGame);
  } catch (error) {
    errorMessage.textContent = error.message;
    errorMessage.hidden = false;
    try {
      renderGame(await request(`/api/games/${game.game_id}`));
      errorMessage.textContent = error.message;
      errorMessage.hidden = false;
    } catch (refreshError) {
      showGlobalError(refreshError.message);
    }
  } finally {
    setBusy(false);
    if (game) {
      renderGame(game);
    }
  }
}

async function pollGame() {
  pollTimer = null;
  if (!game || busy || polling || game.status !== "active" || game.your_turn) {
    return;
  }

  polling = true;
  const gameId = game.game_id;
  try {
    const updatedGame = await request(`/api/games/${gameId}/advance`, {
      method: "POST",
      body: JSON.stringify({}),
    });
    renderGame(updatedGame);
  } catch (error) {
    errorMessage.textContent = error.message;
    errorMessage.hidden = false;
  } finally {
    polling = false;
    if (
      game &&
      game.status === "active" &&
      !game.your_turn &&
      pollTimer === null
    ) {
      const delay = Math.max(0, Number(game.next_agent_action_in || 0));
      pollTimer = setTimeout(pollGame, delay * 1000 + 25);
    }
  }
}

function stopPolling() {
  if (pollTimer !== null) {
    clearTimeout(pollTimer);
    pollTimer = null;
  }
}

function setBusy(value) {
  busy = value;
  for (const button of document.querySelectorAll("button")) {
    if (button.type === "submit" || button.id === "new-game-button") {
      button.disabled = value;
    }
  }
  for (const button of legalActions.querySelectorAll("button")) {
    button.disabled = value;
  }
}

function showGlobalError(message) {
  globalError.textContent = message;
  globalError.hidden = false;
}

newGameForm.addEventListener("submit", startGame);
newGameButton.addEventListener("click", showSetup);
