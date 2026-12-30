# Плагін product

| Команда | Що робить |
|---|---|
| `/product:new <ідея>` | Увесь шлях: ТЗ → аналітика → дизайн → розробка → тестування. Зупиняється, щоб ви затвердили функції та дизайн |
| `/product:analyze` | Конкуренти, відгуки, рекомендовані функції |
| `/product:design` | Аудит зручності та три візуальні напрями з макетами |
| `/product:test` | Тестування, виправлення, повторна перевірка до трьох кіл. «Лише звіт», якщо виправляти не треба |

Роботу виконують агенти `product:analyst`, `product:designer` і `product:tester`. Результати зберігаються в `docs/` у корені проєкту: `spec.md`, `research.md`, `design.md`, `design/`, `test-report.md`.

## Встановлення на своєму комп'ютері

```
/plugin marketplace add Solo01001/app
/plugin install product@solo-plugins
```

Команди працюють, коли плагін є в основній гілці репозиторію. Для хмарних сесій додайте плагін до свого акаунта: https://claude.ai/customize/plugins

## Зміни

Правте файли в `agents/` і `skills/`, після змін збільшуйте `version` у `.claude-plugin/plugin.json`.
