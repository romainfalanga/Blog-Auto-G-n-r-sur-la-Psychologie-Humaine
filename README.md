# Décode ton esprit

Le tableau de bord de Décode ton esprit ouvre Ambre, Ma ligne de vie, Mes proches, Mon enfance, Mes symptômes, Mes sujets, Ma cartographie, Mes bilans, Mes diagnostics et Mon compte. La racine redirige vers `/accueil/`. Les anciennes adresses d’articles et de personnages redirigent vers Ambre. [Site](https://decodetonesprit.fr)

Pour reprendre le travail, consulter les [consignes du dépôt](AGENTS.md), la [note du 20 novembre](docs/reprise-2026-11-20.md) et l’[audit de la plateforme et plan d’amélioration](docs/audit-plateforme-ambre-2026-11-29.md).

## Personnalisation

Dans **Mon compte**, la personne peut décrire son contexte et sa perception d’elle-même. Pour lancer Ambre, le serveur vérifie l’identité renseignée, trois proches, trois événements et les deux cartes complétées et enregistrées. Les champs d’identité destinés aux modèles sont limités au prénom et au contexte déclaré, dont l’âge. Les récits libres peuvent contenir les informations que la personne y écrit. Les événements acceptent des dates approximatives.

Le portrait distingue déclarations et hypothèses. Ses éléments sont rattachés aux sources originales et à leur révision. Une correction ou suppression invalide les anciennes déductions ; la fiction ne devient jamais une biographie réelle. L’espace personnel ne propose plus d’articles à aimer ni de suggestions de lecture : le Worker n’embarque plus le catalogue, et les anciens articles aimés restent uniquement dans l’export du compte.

Le mode de test `FREE_ACCESS_ENABLED=true` permet actuellement d’utiliser la plateforme sans paiement. Le tarif configuré pour une future activation est de 29 EUR/mois après sept jours gratuits. Le paiement dépend de la configuration Stripe.

**Ambre** propose une conversation IA, avec 100 messages et un bilan par mois civil, selon le fuseau de Paris. La présentation reste le premier message des conversations, y compris les fils existants. Elle ne consomme aucun message. L’envoi apparaît immédiatement, avec un indicateur d’attente puis une révélation progressive de la réponse validée. La dictée française du navigateur affiche un texte modifiable, sans envoi automatique ni conservation d’audio par l’application ; sa disponibilité et son service vocal dépendent du navigateur.

Les propositions de modification du portrait, des proches et de la ligne de vie sont sourcées et modifiables avant acceptation. Les capacités sont calculées côté serveur puis revérifiées à la confirmation. Les observations relationnelles proposées sur un proche sont enregistrées dans sa fiche après acceptation. Ambre peut aussi annoter la carte d’enfance à partir des propos de la personne.

Les 161 repères du guide d’entretien orientent les questions d’Ambre. Mon enfance et Mes symptômes ont chacun leur propre banque et leur propre classement. Les bilans présentent des manifestations déclarées, leurs sources, les éléments manquants et les retours de la personne.

## Architecture

Hugo/Netlify sert Mon enfance (`/cartographie/`), Mes symptômes (`/mes-symptomes/`) et la page 404, et relaie les autres pages vers le Worker. Cloudflare Worker/D1 (`journal/`) gère les comptes, les sources personnelles, la conversation et l’analyse du portrait. GitHub Actions relaie l’analyse du portrait pour les contextes longs. Les retards du planificateur sont possibles.

La clé OpenRouter d’Ambre reste un secret Cloudflare. Pour l’analyse des portraits, les Actions s’authentifient par OIDC auprès d’une passerelle qui vérifie versions, bail, droits et budgets avant chaque appel. Les textes privés ne sont écrits ni dans Git, ni dans les articles publics, ni dans les logs Actions.

## Validation

```sh
node scripts/build_navigation.mjs --check
node scripts/build_cartographie_module.mjs --check
python scripts/build_cartographie.py --check
python scripts/build_symptomes_carte.py --check
hugo --minify
HUGO_BIN=<chemin de hugo> node --test tests/*.test.cjs
npm --prefix journal test
python -m unittest discover -s journal/tests -p 'test_personal*.py'
python -m unittest discover -s journal/tests -p 'test_symptomes*.py'
```

Voir [le plan et les décisions V4](docs/plan-accompagnement-v4.md), [le guide backend](journal/README.md), [les contrats V2](docs/contrats-implementation-v2.md), [les résultats algorithmiques et leurs limites](docs/implementation-algorithmique-v2.md) et [la recette de mise en ligne](docs/suivi-implementation-v2.md).

V10 : [plan, revue et validation](docs/plan-ambre-v10.md), [contrat de capacités](docs/plan-capacites-v10.md), [interface](docs/plan-interface-v10.md).

[Plan de refonte de l’espace personnel](docs/plan-espace-ambre-v14.md).

[Plan de navigation, proches et parcours cliniques](docs/plan-v17.md).
