-- One Postgres instance, separate databases by owner of the data:
--   agent  : dialogs, requests, memory facts (source of truth), proposals, KB corpus, traces metadata
--   domain : the NimbusDesk HTTP service (accounts, service statuses, tickets)
CREATE DATABASE domain;
