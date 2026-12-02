"use strict";

document.addEventListener("DOMContentLoaded", function () {
    const appShell = document.getElementById("app-shell");
    const form = document.getElementById("chat-form");
    const input = document.getElementById("input");
    const sendButton = document.getElementById("send-button");
    const conversation = document.getElementById("conversation");
    const welcomeState = document.getElementById("welcome-state");
    const messages = document.getElementById("messages");
    const menuToggle = document.getElementById("menu-toggle");
    const sidebarBackdrop = document.getElementById("sidebar-backdrop");
    const categoryButtons = document.querySelectorAll(".category-button");
    const suggestionButtons = document.querySelectorAll(".suggestion-card");
    const mobileLayout = window.matchMedia("(max-width: 767px)");
    let isSending = false;

    function scrollToLatestMessage() {
        const behavior = window.matchMedia("(prefers-reduced-motion: reduce)").matches
            ? "auto"
            : "smooth";
        conversation.scrollTo({ top: conversation.scrollHeight, behavior: behavior });
    }

    function addMessage(role, text) {
        const message = document.createElement("article");
        message.className = "message message--" + role;

        const avatar = document.createElement("span");
        avatar.className = "message-avatar";
        avatar.setAttribute("aria-hidden", "true");
        avatar.textContent = role === "user" ? "V" : "A";

        const body = document.createElement("div");
        body.className = "message-body";

        const author = document.createElement("span");
        author.className = "message-author";
        author.textContent = role === "user" ? "Você" : "AutoMatch";

        const paragraph = document.createElement("p");
        paragraph.className = "message-text";
        paragraph.textContent = text;

        body.append(author, paragraph);
        message.append(avatar, body);
        messages.append(message);
        scrollToLatestMessage();
        return message;
    }

    function addLoadingMessage() {
        const message = document.createElement("article");
        message.className = "message message--bot message--loading";
        message.setAttribute("aria-label", "AutoMatch está preparando uma resposta");

        const avatar = document.createElement("span");
        avatar.className = "message-avatar";
        avatar.setAttribute("aria-hidden", "true");
        avatar.textContent = "A";

        const body = document.createElement("div");
        body.className = "message-body";

        const dots = document.createElement("span");
        dots.className = "loading-dots";
        dots.setAttribute("aria-hidden", "true");
        for (let index = 0; index < 3; index += 1) {
            dots.append(document.createElement("span"));
        }

        body.append(dots);
        message.append(avatar, body);
        messages.append(message);
        scrollToLatestMessage();
        return message;
    }

    function setBusy(busy) {
        isSending = busy;
        input.disabled = busy;
        sendButton.disabled = busy;
        categoryButtons.forEach(function (button) {
            button.disabled = busy;
        });
        suggestionButtons.forEach(function (button) {
            button.disabled = busy;
        });
        messages.querySelectorAll(".retry-button").forEach(function (button) {
            button.disabled = busy;
        });
    }

    function errorMessageFor(error) {
        if (error.message === "network") {
            return "Não foi possível conectar ao serviço. Verifique sua conexão e tente novamente.";
        }
        if (error.message === "invalid-response") {
            return "O serviço retornou uma resposta inválida. Tente novamente mais tarde.";
        }
        if (error.message.indexOf("http:") === 0) {
            return "Não foi possível obter uma resposta (HTTP " + error.message.slice(5) + "). Tente novamente.";
        }
        return "Ocorreu um erro ao enviar sua mensagem. Tente novamente.";
    }

    function addErrorMessage(text, retry) {
        const message = document.createElement("article");
        message.className = "message message--bot message--error";
        message.setAttribute("role", "alert");

        const avatar = document.createElement("span");
        avatar.className = "message-avatar";
        avatar.setAttribute("aria-hidden", "true");
        avatar.textContent = "A";

        const body = document.createElement("div");
        body.className = "message-body";

        const author = document.createElement("span");
        author.className = "message-author";
        author.textContent = "Não foi possível responder";

        const paragraph = document.createElement("p");
        paragraph.className = "message-text";
        paragraph.textContent = text;

        const retryButton = document.createElement("button");
        retryButton.className = "retry-button";
        retryButton.type = "button";
        retryButton.textContent = "Tentar novamente";
        retryButton.addEventListener("click", function () {
            if (isSending) return;
            message.remove();
            requestResponse(retry);
        });

        body.append(author, paragraph, retryButton);
        message.append(avatar, body);
        messages.append(message);
        scrollToLatestMessage();
    }

    async function requestResponse(text) {
        setBusy(true);
        const loadingMessage = addLoadingMessage();

        try {
            let response;
            try {
                response = await fetch("/chat", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ mensagem: text })
                });
            } catch (error) {
                throw new Error("network");
            }

            if (!response.ok) {
                throw new Error("http:" + response.status);
            }

            let data;
            try {
                data = await response.json();
            } catch (error) {
                throw new Error("invalid-response");
            }

            if (!data || typeof data.resposta !== "string") {
                throw new Error("invalid-response");
            }

            loadingMessage.remove();
            addMessage("bot", data.resposta);
        } catch (error) {
            loadingMessage.remove();
            addErrorMessage(errorMessageFor(error), text);
        } finally {
            setBusy(false);
            input.focus();
        }
    }

    async function sendMessage(messageText, clearInput) {
        if (isSending) return;
        const text = messageText.trim();
        if (!text) return;

        welcomeState.hidden = true;
        messages.hidden = false;
        addMessage("user", text);
        if (clearInput) input.value = "";
        closeMenu();
        await requestResponse(text);
    }

    function setMenuOpen(open) {
        appShell.classList.toggle("is-menu-open", open);
        menuToggle.setAttribute("aria-expanded", String(open));
        menuToggle.setAttribute("aria-label", open ? "Fechar categorias" : "Abrir categorias");
    }

    function closeMenu() {
        if (mobileLayout.matches) {
            setMenuOpen(false);
        }
    }

    form.addEventListener("submit", function (event) {
        event.preventDefault();
        sendMessage(input.value, true);
    });

    document.querySelectorAll("[data-message]").forEach(function (button) {
        button.addEventListener("click", function () {
            sendMessage(button.dataset.message || "", false);
        });
    });

    menuToggle.addEventListener("click", function () {
        setMenuOpen(!appShell.classList.contains("is-menu-open"));
    });

    sidebarBackdrop.addEventListener("click", function () {
        setMenuOpen(false);
    });

    document.addEventListener("keydown", function (event) {
        if (event.key === "Escape" && appShell.classList.contains("is-menu-open")) {
            setMenuOpen(false);
            menuToggle.focus();
        }
    });
});
