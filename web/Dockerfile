# Image de l'interface web de test (Excellence 1)
# Serveur web léger nginx : sert la page et relaie les appels vers l'API
FROM nginx:alpine

LABEL maintainer="Sarra Souidi"
LABEL description="Interface web pour tester l'API de prédiction de pluie"

# Configuration nginx (page + relais /api/ -> conteneur de l'API)
COPY nginx.conf /etc/nginx/conf.d/default.conf

# Page web
COPY index.html /usr/share/nginx/html/index.html

EXPOSE 80
