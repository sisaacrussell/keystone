-- Bootstrap the UniFi Protect 7.3+ Find Anything vector database (isSearchHost).
-- Protect rotates the login password on adoption via changeUserPassword.
SET client_min_messages = warning;

SELECT 'CREATE ROLE "unifi-protect" WITH LOGIN'
WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'unifi-protect')
\gexec

DO $$ BEGIN
  IF EXISTS (
    SELECT 1 FROM pg_roles
    WHERE rolname = 'unifi-protect' AND (
      rolsuper OR rolreplication OR rolbypassrls OR rolcreatedb OR rolcreaterole OR NOT rolcanlogin
    )
  ) THEN
    RAISE EXCEPTION 'Role "unifi-protect" has incompatible privileges';
  END IF;
END $$;

-- Keystone rotates the unifi-protect password by entering that role, which needs
-- membership with SET only (no CREATEROLE and no ADMIN option).
SELECT 'CREATE ROLE keystone LOGIN'
WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'keystone')
\gexec
ALTER ROLE keystone NOCREATEROLE;
SELECT format('REVOKE "unifi-protect" FROM keystone GRANTED BY %I CASCADE', g.rolname)
FROM pg_auth_members m
JOIN pg_roles r ON r.oid = m.roleid
JOIN pg_roles u ON u.oid = m.member
JOIN pg_roles g ON g.oid = m.grantor
WHERE r.rolname = 'unifi-protect'
  AND u.rolname = 'keystone'
  AND (m.admin_option OR m.inherit_option OR NOT m.set_option)
\gexec
GRANT "unifi-protect" TO keystone WITH ADMIN FALSE, INHERIT FALSE, SET TRUE;

-- On a bundled restart, just ensure the rotation role and grant.
\if :{?keystone_roles_only}
\quit
\endif

SELECT 'CREATE DATABASE "unifi-protect" OWNER "unifi-protect" ENCODING ''UTF8'''
WHERE NOT EXISTS (SELECT 1 FROM pg_database WHERE datname = 'unifi-protect')
\gexec

\connect "unifi-protect"
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;
CREATE EXTENSION IF NOT EXISTS intarray;
