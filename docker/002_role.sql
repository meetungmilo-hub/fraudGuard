\getenv api_password FG_API_PASSWORD
CREATE ROLE fg_api LOGIN PASSWORD :'api_password';
GRANT SELECT, INSERT ON predictions TO fg_api;
