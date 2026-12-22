## Avviare la demo

1. è stato utilizzato Python 3.12
2. Per le modalità con SLM, installare e avviare Ollama. In PowerShell, scaricare il modello con `ollama pull qwen2.5:1.5b`.
3. Aprire [AVVIA_DEMO.bat] scegliere un livello e selezionare PPO + SLM + replanning. Premere Spazio per avviare o mettere in pausa, R per ricominciare ed Esc per tornare al menu.

La modalità consigliata usa automaticamente lo stesso checkpoint finale su tutti e nove i livelli originali. Nella verifica finale ha completato 9 livelli su 9, otto con il 100% della massa iniziale e uno con il 75%.

### Modalità disponibili

| Modalità               | Comportamento                                                                                                     |
| ---------------------- | ----------------------------------------------------------------------------------------------------------------- |
| Manuale                | L’utente inclina la piattaforma con le frecce.                                                                    |
| PPO                    | La policy sceglie direttamente le azioni di inclinazione.                                                         |
| PPO + euristica        | Un pianificatore a regole seleziona i subgoal e PPO controlla l’inclinazione. Funziona senza Ollama.              |
| PPO + SLM              | Qwen2.5 1.5B propone il piano iniziale. PPO controlla l’inclinazione seguendo i waypoint.                         |
| PPO + SLM + replanning | Il sistema può richiedere un nuovo piano durante l’episodio, per esempio se il bersaglio diventa irraggiungibile. |

Se il modello restituisce un piano non valido, il sistema può passare al pianificatore a regole. Il pannello indica quando entra in funzione questo ripiego.
