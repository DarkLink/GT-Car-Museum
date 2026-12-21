# Security policy

## Reporting

Do not open a public issue for a vulnerability or for leaked game assets,
keys, save data, or personal information. Use GitHub's private vulnerability
reporting / Security Advisory feature for this repository, or contact the
maintainer listed in `CODEOWNERS` through their GitHub profile. Include the
affected path, a minimal reproduction, and the impact. Do not attach keys,
game dumps, save files, or extracted text.

## Rights-holder notices (copyright, trademark, other rights)

Copyright and trademark notices are not security vulnerabilities. Do not post
notices, legal correspondence, game files, keys, or private evidence in public
issues. Contact the maintainer listed in `CODEOWNERS` through a private channel
and include the affected repository URL, version/commit, paths, and the basis
of the notice.

Maintainers should preserve the notice, affected version/path, and relevant
authorization records locally; pause distribution of the challenged material
and follow platform deadlines. Do not send a counter-notice or share private
material without maintainer/legal authorization. This project does not provide
legal advice.

## Scope

In scope:

- code execution, path traversal, or overwrite risks in archive/config/pack
  parsing and in `public-vfs` `PVFS` handling;
- guard or CI bypasses that could admit forbidden content;
- accidental disclosure of local paths, credentials, or private companion
  data;
- unsafe default write behaviour (for example writing outside the configured
  output directory or into a read-only source tree).

Out of scope: requests for key extraction, help obtaining keys or unauthorized
tools, implementing decryption/encryption or encrypted-volume editing in the
public tree, save editing, or live game deployment. Those are not public
features. The retained GT5 import path only calls a user-supplied external
GTToolsSharp with a user-supplied key directory; the project does not provide
keys, tools, or key-extraction assistance, and no legal approval or
"personal research" exemption is claimed.

## Handling secrets and game data

- `key.json`, keysets, saves, game archives, reference packs, and outputs are
  never committed. If any are suspected of leaking, revoke/rotate the affected
  credential and open a private report immediately.
- The public tree does not read `workspace/private/` or any companion code.
- Reporters should redact local usernames and drive paths from logs.
