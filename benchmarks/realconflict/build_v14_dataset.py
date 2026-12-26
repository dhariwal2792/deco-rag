"""Build RealConflict-v1.4 (no GPU) from v1.3 + official IETF RFC full texts & errata.

Implements Phase 2 (Tasks 2A–2D) without ever modifying any v13_* file:
  - Uniform whitespace normalization and synthetic RFC wrapper cleanup across all classes/domains.
  - Drops 3 non-substantive IETF ACTIVE_CONFLICT items (logged with exact reasons).
  - Rebuilds all 40 kept IETF ACTIVE_CONFLICT items using full RFC paragraphs around the
    disputed clause (published paragraph vs. corrected paragraph in contiguous ~850–1,050 char
    RFC windows) and applies audited Task 2C questions/claims so the two passages give
    genuinely different answers to the question asked.
  - Repairs all 9 non-conflict IETF items whose distractor passages carried the old errata prefix.
  - Adds 62 pure-editorial IETF NONE pairs (typos/punctuation/spelling/grammar errata with
    identical technical meaning) extracted through the exact same RFC paragraph-window function
    (zero class-specific trimming) with verified Q&A and verbatim required_facts in both passages.
  - Writes v14_full.jsonl, v14_repair_log.json, and v14_giveaway_report.json.

Usage:
    python -m benchmarks.realconflict.build_v14_dataset
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

from benchmarks.realconflict.check_giveaways import evaluate_giveaways
from benchmarks.realconflict.schema import Domain, audit_header_leakage, strip_lifecycle_headers

V13_PATH = Path("results/realconflict_v13_final/v13_full.jsonl")
V14_RESULTS_DIR = Path("results/realconflict_v14_final")
V14_DATA_PATH = Path("data/benchmarks/realconflict_1000/v14_full.jsonl")
RFC_DIR = Path("data/realconflict_raw/ietf/rfcs")
ERRATA_PATH = Path("data/realconflict_raw/ietf/errata.json")
IETF_META_PATH = Path("data/realconflict_raw/ietf/selected_metadata.json")

# ---------------------------------------------------------------------------
# Task 2C: Audited drops (3 items where erratum is not a substantive conflict)
# ---------------------------------------------------------------------------
DROPPED_IETF_CONFLICTS: dict[str, str] = {
    "v12_act_0014": "RFC 3473 EID 267: bibliography reference-number typo (RFC 2401 vs 2402/2406 in References), not a normative protocol conflict; original question also asked for publication date ('November 1998') where both passages agree.",
    "v12_act_0020": "RFC 793 EID 1561: purely editorial pronoun clarification ('which'/'its') in LAST-ACK state description; both passages state the identical TCP state semantics.",
    "v12_act_0031": "RFC 6265 EID 3663: appends an informative cross-reference note about RFC 3986 URI equivalence without changing the cookie-path matching rule (both passages state identical matching criteria).",
}

# ---------------------------------------------------------------------------
# Per-EID clean orig/corr snippet overrides where errata.json embedded reporter
# commentary, diff bars, section prefixes, or ellipses (preserving verbatim RFC text)
# ---------------------------------------------------------------------------
EID_SNIPPET_FIXES: dict[str, tuple[str, str]] = {
    "191": (
        '<SignatureMethod Algorithm="http://www.w3.org/2001/04/xmldsig-more/rsa-ripemd160" />',
        '<SignatureMethod Algorithm="http://www.w3.org/2001/04/xmldsig-more#rsa-ripemd160" />',
    ),
    "218": (
        "A Message Tracking Status Notification (MTSN) is intended to be returned as the body of a Message Tracking request [RFC-MTRK-MTQP].",
        "A Message Tracking Status Notification (MTSN) is intended to be returned as the body of a Message Tracking response [RFC-MTRK-MTQP].",
    ),
    "266": (
        "The ToUnicode output never contains more code points than its input.",
        "The Punycode decoder can never output more code points than it inputs, but Nameprep can, and therefore ToUnicode can.",
    ),
    "1089": (
        'IP6-multicast = hexpart [ "/" integer ]',
        'IP6-multicast = IP6-address [ "/" integer ]',
    ),
    "3529": (
        "When tracking interface statistics, the counter of the outgoing interface is incremented for a successfully fragmented datagram.",
        "When tracking interface statistics, the counter of the outgoing interface is incremented for a successfully created datagram fragment.",
    ),
    "3032": (
        "OK [UNSEEN <n>] The message sequence number of the first unseen message in the mailbox. If this is missing, the client can not make any assumptions about the first unseen message in the mailbox, and needs to issue a SEARCH command if it wants to find it.",
        "OK [UNSEEN <n>] The message sequence number of the first unseen message in the mailbox. If there are any unseen messages in the mailbox, an UNSEEN response MUST be sent, if not it MUST be omitted. If this is missing, the client cannot make any assumptions about the first unseen message in the mailbox, and needs to issue a SEARCH command if it wants to find it.",
    ),
    "7379": (
        "The Simple PKI Response consists of a SignedData with no EncapsulatedContentInfo and no SignerInfo.",
        "The Simple PKI Response consists of a SignedData with no eContent field in the EncapsulatedContentInfo and no SignerInfo.",
    ),
    "5669": (
        "Value: This is the value used to identify the curve. These values MUST be unique. The value can be a positive integer, a negative integer, or a string.",
        "Value: This is the value used to identify the key type. These values MUST be unique. The values are positive integers.",
    ),
    "6269": (
        "A server MUST discard any Solicit, Confirm, Rebind, or Information-request messages it receives with a Layer 3 unicast destination address.",
        "A server MUST discard any Solicit, Confirm, or Rebind messages it receives with a Layer 3 unicast destination address.",
    ),
    "6309": (
        "Receiving any frame other than HEADERS or PRIORITY on a stream in this state MUST be treated as a connection error (Section 5.4.1) of type PROTOCOL_ERROR.",
        "Receiving any frame defined in this document other than HEADERS or PRIORITY on a stream in this state MUST be treated as a connection error (Section 5.4.1) of type PROTOCOL_ERROR. Frames of unknown types are ignored.",
    ),
    "7628": (
        "The top-level wrapper in environments where an encryption-only key is being certified.",
        "The top-level wrapper in environments where an encryption-only key is being certified or where a shared-secret exists, but a PKI-based trust (needed for SignedData) has not yet been established.",
    ),
    "8589": (
        "for the purpose of map key equivalence, NaN values are equivalent if they have the same significand after zero-extending both significands at the right to 64 bits.",
        "for the purpose of map key equivalence, NaN values are equivalent if they have the same significand after zero-extending both significands at the right to 64 bits, and if they both have the same sign bit.",
    ),
    "1565": (
        "Type of Service = Precedence: routine, Delay: normal, Throughput: normal, Reliability: normal; or 00000000.",
        "Type of Service = Precedence, Delay: normal, Throughput: normal, Reliability: normal; or XXX00000. where XXX are the three bits determining precedence, e.g. 000 means routine.",
    ),
    "3525": (
        "The number of IP datagrams that would require fragmentation in order to be transmitted. When tracking interface statistics, the counter of the outgoing interface is incremented for a successfully fragmented datagram.",
        "The number of IP datagrams that would require fragmentation in order to be transmitted. When tracking interface statistics, the counter of the outgoing interface is incremented for a datagram requiring fragmentation.",
    ),
    "3527": (
        "The number of IP datagrams that would require fragmentation in order to be transmitted. When tracking interface statistics, the counter of the outgoing interface is incremented for a successfully fragmented datagram.",
        "The number of IP datagrams that would require fragmentation in order to be transmitted. When tracking interface statistics, the counter of the outgoing interface is incremented for a datagram requiring fragmentation.",
    ),
    "2864": (
        "struct { ClientCertificateType certificate_types<1..2^8-1>; DistinguishedName certificate_authorities<0..2^16-1>; } CertificateRequest;",
        "struct { ClientCertificateType certificate_types<1..2^8-1>; SignatureAndHashAlgorithm supported_signature_algorithms<2..2^16-2>; DistinguishedName certificate_authorities<0..2^16-1>; } CertificateRequest;",
    ),
    "9258": (
        "Received: from mail.forwarder.example (mail.forwarder.example [IPv6:2001:db8::23ac]) by mail.gen.example (Postfix) with ESMTP id 5E8B0C159826 for <x@gen.example>; Sun, 14 Aug 2022 07:58:29 -0700 (PDT)",
        "Received: from mail.forwarder.example (mail.forwarder.example [192.0.2.2]) by mail.gen.example (Postfix) with ESMTP id 5E8B0C159826 for <x@gen.example>; Mon, 18 Jul 2022 22:57:48 -0700 (PDT)",
    ),
}

# ---------------------------------------------------------------------------
# Task 2C: Rewritten questions & claims for IETF ACTIVE_CONFLICT items whose
# v1.3 question did not target the exact point of disagreement between passages
# Format: query_id -> (new_query, claim_orig, claim_corr, reason_for_rewrite)
# ---------------------------------------------------------------------------
REWRITTEN_CONFLICT_QA: dict[str, tuple[str, str, str, str]] = {
    "v12_act_0001": (
        "What structure is summed when computing the one's complement checksum?",
        "The one's complement sum is computed over the data structure.",
        "The one's complement sum is computed specifically over the ICMP Extension Structure.",
        "v1.3 question asked why the checksum field is zeroed (identical in both passages); rewritten to target what structure is summed.",
    ),
    "v12_act_0009": (
        "How do unacknowledged HEARTBEAT chunks affect an endpoint's consecutive retransmission counter on multi-homed peers?",
        "The counter includes all unacknowledged HEARTBEAT chunks across all destination transport addresses.",
        "Only unacknowledged HEARTBEAT chunks on the path currently used for data transfer increment the counter; those on other paths do not.",
        "v1.3 question asked only what the counter tracks in general (both agreed); rewritten to target HEARTBEAT chunks on non-active paths.",
    ),
    "v12_act_0011": (
        "What is the exact Algorithm URI string for RSA with RIPEMD-160 in the SignatureMethod element?",
        "http://www.w3.org/2001/04/xmldsig-more/rsa-ripemd160",
        "http://www.w3.org/2001/04/xmldsig-more#rsa-ripemd160",
        "v1.3 question asked only for the algorithm name (both gave RSA with RIPEMD-160); rewritten to ask for the exact Algorithm URI.",
    ),
    "v12_act_0012": (
        "In which Message Tracking message type is a Message Tracking Status Notification (MTSN) intended to be returned as the body?",
        "Returned as the body of a Message Tracking request.",
        "Returned as the body of a Message Tracking response.",
        "Clarified question phrasing to target request vs. response directly.",
    ),
    "v12_act_0015": (
        "After which SMTP error status code class following DATA completion with <CRLF>.<CRLF> must the server not make subsequent delivery attempts?",
        "After returning a permanent error status (5yz) code.",
        "After returning a transient failure status (4yz) code.",
        "v1.3 question asked for the server's action (identical in both); rewritten to target the status code class (5yz vs 4yz).",
    ),
    "v12_act_0017": (
        "Which rule name is referenced on the right-hand side of the IP6-multicast ABNF definition?",
        "IP6-multicast is defined using hexpart [ \"/\" integer ].",
        "IP6-multicast is defined using IP6-address [ \"/\" integer ].",
        "v1.3 question asked for hex4 digit count (1*4HEXDIG in both); rewritten to target IP6-multicast rule definition.",
    ),
    "v12_act_0018": (
        "Under what conditions does the nofeedback timer expiration clause apply?",
        "When the sender does not yet have an RTT sample and has not yet received feedback from the receiver.",
        "When the sender has no RTT sample and no feedback from the receiver, or when p == 0.",
        "v1.3 passages were truncated before 'or when p == 0'; question tightened to match full clause.",
    ),
    "v12_act_0026": (
        "When a list of RTP payload type numbers is given in the <fmt> sub-fields, how is the session's payload format selected?",
        "The first format in the list SHOULD be used as the default format for the session.",
        "The formats are listed in order of preference and the first acceptable format from the beginning of the list SHOULD be used.",
        "v1.3 question asked about 'preferred format' phrasing; rewritten to target default-format vs. ordered-preference selection.",
    ),
    "v12_act_0029": (
        "What fields and length bounds are defined inside the CertificateRequest structure?",
        "CertificateRequest contains certificate_types and certificate_authorities (no supported_signature_algorithms field).",
        "CertificateRequest includes SignatureAndHashAlgorithm supported_signature_algorithms<2..2^16-2>.",
        "Aligned question with actual published RFC 5246 A.4.2 vs. EID 2864 structure.",
    ),
    "v12_act_0030": (
        "How should an IMAP server handle the UNSEEN untagged OK response when a mailbox has no unseen messages?",
        "UNSEEN is listed as a REQUIRED OK untagged response without requiring omission when zero unseen messages exist.",
        "If there are no unseen messages in the mailbox, the UNSEEN response MUST be omitted.",
        "v1.3 question asked for the minimum number of unseen messages (both gave 1); rewritten to target omission when none exist.",
    ),
    "v12_act_0032": (
        "Can JavaScript's eval() function be used to parse every compliant JSON text?",
        "Yes; the text states it is possible to use JavaScript's eval() function to parse JSON texts without qualification.",
        "No; eval() can parse most, but not all, JSON texts.",
        "Tightened question to highlight all vs. most-but-not-all JSON texts.",
    ),
    "v12_act_0036": (
        "In a Simple PKI Response, what component of SignedData is specified to be absent alongside SignerInfo?",
        "No EncapsulatedContentInfo is present in SignedData.",
        "Only the eContent field inside EncapsulatedContentInfo is absent.",
        "v1.3 question presupposed eContent is absent (both agreed); rewritten to target EncapsulatedContentInfo vs. eContent field.",
    ),
    "v12_act_0037": (
        "Which timer is started when sending COOKIE ECHO and canceled upon receiving COOKIE-ACK?",
        "The T1-init timer is started on COOKIE ECHO and canceled on COOKIE-ACK.",
        "The T1-cookie timer is started on COOKIE ECHO and canceled on COOKIE-ACK.",
        "v1.3 question asked for the purpose of T1-init; rewritten to ask which timer governs COOKIE ECHO / COOKIE-ACK.",
    ),
    "v12_act_0041": (
        "Are there any exceptions to the requirement that the Crypto-Binding TLV be exchanged and verified before the final Result TLV exchange?",
        "No exceptions are stated: it MUST be exchanged and verified before the final Result TLV exchange unconditionally.",
        "Yes: the rule applies except as noted below in the specification.",
        "v1.3 question asked for the general requirement (both agreed); rewritten to target whether exceptions exist.",
    ),
    "v12_act_0042": (
        "Does a byte-range-spec whose first-byte-pos is equal to the current length of the selected representation fail to overlap the current extent?",
        "Failing to overlap means first-byte-pos values are strictly greater than the current length.",
        "Failing to overlap means first-byte-pos values are greater than or equal to the current length.",
        "v1.3 question asked what happens when first-byte-pos exceeds length (both agreed); rewritten to target equality.",
    ),
    "v12_act_0043": (
        "What does the Value column identify in this registry, and what data types are permitted for it?",
        "It identifies the curve and can be a positive integer, a negative integer, or a string.",
        "It identifies the key type and can only be a positive integer.",
        "v1.3 question asked whether values must be unique (both agreed); rewritten to target entity and allowed types.",
    ),
    "v12_act_0045": (
        "Which extension headers are included in IPv6 Per-Fragment headers when extension headers use a non-default order?",
        "All headers up to and including the Routing header if present, else Hop-by-Hop Options, else none.",
        "In non-default order, all headers required to appear before the Fragment Header.",
        "v1.3 question did not specify non-default extension header order (both agreed on recommended order).",
    ),
    "v12_act_0047": (
        "How must an HTTP/2 endpoint handle a frame of an unknown type received on a stream in this state?",
        "Receiving any frame other than HEADERS or PRIORITY MUST be treated as a PROTOCOL_ERROR connection error.",
        "Only frames defined in the specification trigger PROTOCOL_ERROR; frames of unknown types are ignored.",
        "v1.3 question asked which error code is triggered (PROTOCOL_ERROR in both); rewritten to target unknown frame types.",
    ),
    "v12_act_0048": (
        "In what environments is AuthenticatedData specified as the top-level wrapper?",
        "Only in environments where an encryption-only key is being certified.",
        "In environments where an encryption-only key is being certified, or where a shared secret exists without established PKI-based trust.",
        "v1.3 question asked only about encryption-only key environments (both agreed); rewritten to ask all permitted environments.",
    ),
    "v12_act_0049": (
        "What conditions must two NaN values satisfy to be equivalent as CBOR map keys?",
        "They must have the same significand after zero-extending both significands at the right to 64 bits.",
        "They must have the same 64-bit zero-extended significand and the same sign bit.",
        "v1.3 question asked for the bit length (64 bits in both); rewritten to ask the full equivalence conditions.",
    ),
    "v12_act_0050": (
        "In the spoofing scenario, which domain is the Author Domain and which is the Authenticated Identifier?",
        "Author Domain is evil.example.com and Authenticated Identifier is mail.example.com.",
        "Author Domain is mail.example.com and Authenticated Identifier is evil.example.com.",
        "v1.3 question asked a yes/no question (both said yes); rewritten to target the swapped domains.",
    ),
    "v12_act_0051": (
        "Does the specification prohibit setting MinHopRankIncrease to 0?",
        "The clause defines MinHopRankIncrease as a 16-bit unsigned integer with a default value, without prohibiting 0.",
        "MinHopRankIncrease MUST NOT be 0.",
        "v1.3 question asked for the default value (identical in both); rewritten to target whether 0 is prohibited.",
    ),
    "v12_act_0054": (
        "When a sender does not know its own DN, under what condition must the senderKID field hold an identifier?",
        "Whenever the sender does not know its own DN (unconditional in such a case).",
        "Only if the sender does not know its own DN and protects the message using a shared secret.",
        "v1.3 question already assumed shared secret (both agreed); rewritten to target the condition for requiring senderKID.",
    ),
    "v12_act_0056": (
        "What condition on a received compound Join/Prune message containing Prune(S,G,rpt) triggers the transition to Prune state and Expiry Timer restart?",
        "Any compound Join/Prune message containing Prune(S,G,rpt) triggers the transition and Expiry Timer restart.",
        "The message must be received on interface I with its Upstream Neighbor Address set to the router's primary IP address on interface I.",
        "v1.3 question asked what happens to Expiry Timer (identical in both); rewritten to target the Upstream Neighbor Address requirement.",
    ),
    "v12_act_0057": (
        "What Precedence value and binary bit pattern are specified for the TCP/Lower-Level Interface Type of Service?",
        "Precedence is fixed to routine with binary bit pattern 00000000.",
        "Precedence is variable (3 bits XXX) with binary bit pattern XXX00000.",
        "v1.3 question asked for the Reliability field (normal in both); rewritten to target Precedence and the binary bit pattern.",
    ),
    "v12_act_0059": (
        "Which event increments the outgoing interface counter in the ipSystemStatsOutFragReqds description?",
        "A successfully fragmented datagram.",
        "A datagram requiring fragmentation.",
        "v1.3 passages were truncated before the disputed phrase; question tightened to name the exact MIB counter.",
    ),
    "v12_act_0060": (
        "Which event increments the outgoing interface counter in the ipIfStatsOutFragReqds description?",
        "A successfully fragmented datagram.",
        "A datagram requiring fragmentation.",
        "v1.3 passages were truncated before the disputed phrase; question tightened to name the exact MIB counter.",
    ),
    "v12_act_0061": (
        "What numeric upper bound is placed on the initial value of a dialog sequence number?",
        "No explicit numeric upper bound is given; it is chosen so subsequent requests within the call will not wrap around.",
        "The initial value must be less than 2**31 so subsequent requests will not exceed 2**32-1 or wrap to 0.",
        "v1.3 question asked for minimum value; rewritten to target the explicit < 2**31 upper bound.",
    ),
    "v12_act_0065": (
        "When must the server send an Intermediate-Result TLV inside the tunnel?",
        "Only if more than one method is going to be executed in the tunnel, upon method completion.",
        "Upon completion of each EAP authentication method in the tunnel.",
        "v1.3 question asked for the purpose of Intermediate-Result TLV (identical in both); rewritten to target when it must be sent.",
    ),
}

# ---------------------------------------------------------------------------
# Task 2B #3: 62 Curated Pure-Editorial IETF Errata NONE Pairs
# Each entry: (rfc_num, eid, query, gold_answer, required_facts_in_both_passages)
# Every single entry has been manually audited to be purely editorial (typo,
# spelling, punctuation, article, or duplicate word) with identical technical
# meaning and verbatim required_facts present in both published and corrected text.
# ---------------------------------------------------------------------------
CURATED_EDITORIAL_NONE: list[tuple[int, str, str, str, list[str]]] = [
    (4122, "184", "How should UUIDs generated from the same name in two different namespaces relate to each other?", "They should be different with very high probability.", ["different", "two different namespaces"]),
    (2045, "512", "How must tspecials characters be represented when used within MIME parameter values?", "They must be enclosed in a quoted-string.", ["quoted-string", "parameter values"]),
    (2616, "653", "Does using the term variant for a resource representation necessarily mean the resource undergoes content negotiation?", "No; use of the term variant does not necessarily imply that the resource is subject to content negotiation.", ["does not necessarily imply", "content negotiation"]),
    (2818, "1077", "What does the wildcard character '*' match in certificate identity names?", "It matches any single domain name component.", ["wildcard", "single domain name component"]),
    (5322, "1766", "When an addr-spec local string can be represented as a dot-atom, which form should be used?", "The dot-atom form SHOULD be used instead of quoted-string.", ["dot-atom", "SHOULD be used"]),
    (5303, "2594", "What version of the 10589 reference does this document update to?", "It updates the reference to the 2002 version.", ["2002", "10589"]),
    (4210, "2616", "Why is it recommended that PBMParameter fields remain constant throughout a single transaction?", "To reduce the overhead associated with PasswordBasedMac computation.", ["reduce the overhead", "PasswordBasedMac"]),
    (5849, "2718", "In what encoding state are the parameters listed for use in the signature base?", "They are fully decoded parameters.", ["fully decoded", "parameters"]),
    (5322, "3048", "When should the Resent-Sender header field not be used?", "Resent-Sender SHOULD NOT be used if it would be identical to Resent-From.", ["Resent-Sender", "identical to"]),
    (5849, "3328", "What should designers of additional signature methods check regarding the signature base string?", "They should evaluate the compatibility of the signature base string with their security requirements.", ["compatibility", "security requirements"]),
    (2045, "3442", "Is the Content-Description header field mandatory or optional in MIME?", "The Content-Description header field is always optional.", ["Content-Description", "always optional"]),
    (6749, "3500", "What tokens does the authorization server return if the client authentication, authorization code, and redirection URI are valid?", "It responds with an access token and, optionally, a refresh token.", ["access token", "refresh token"]),
    (3414, "3612", "What value does the User-based Security module compute using maxMessageSize?", "It uses maxMessageSize to calculate maxSizeResponseScopedPDU.", ["maxSizeResponseScopedPDU"]),
    (6407, "3861", "What does the Group Domain of Interpretation (GDOI) provide for secure group and multicast applications?", "It provides a group key management protocol so group members share common security policy and keying material.", ["security policy", "keying material"]),
    (7230, "4050", "What HTTP status code must a server return if a request contains whitespace between a header field-name and colon?", "The server MUST reject the request with 400 (Bad Request).", ["400", "Bad Request"]),
    (7231, "4225", "Which RFC and section define the OWS, BWS, and RWS whitespace rules referenced in this grammar?", "RFC 7230, Section 3.2.3.", ["RFC7230", "3.2.3"]),
    (7049, "4294", "What byte value marks the start of an indefinite-length map in the CBOR example?", "0xBF starts the indefinite-length map, and 0xFF marks the break.", ["BF", "indefinite-length map"]),
    (7231, "4436", "Which status code should an origin server send when a DELETE action has been enacted and no further information is supplied?", "The origin server SHOULD send a 204 (No Content) status code.", ["204", "No Content"]),
    (7231, "4452", "Why must automatic redirection of 3xx responses be performed carefully for methods not known to be safe?", "Because the user might not wish to redirect an unsafe request.", ["unsafe request", "Section 4.2.1"]),
    (7230, "4891", "What byte range defines obs-text in the HTTP quoted-string grammar?", "obs-text is defined as %x80-FF.", ["%x80-FF", "obs-text"]),
    (6844, "5090", "How do the TTL and data compare across Resource Records within the same RRSet?", "The time to live is always the same on all RRs in an RRSet, while the data may differ.", ["time to live", "always the same"]),
    (6991, "5105", "What happens when a 32-bit monotonic counter reaches its maximum value of 2^32-1?", "It wraps around and starts increasing again from zero.", ["2^32-1", "wraps around"]),
    (8446, "5627", "In TLS versions prior to TLS 1.3, what was the server required to enforce for SNI during a resumption handshake?", "The server was required to enforce that the SNI value associated with the session matches the one specified in the resumption handshake.", ["SNI", "resumption handshake"]),
    (5019, "5740", "How should an OCSP responder behave when it cannot handle an unsupported option in a request?", "It SHOULD return the most complete response it can.", ["most complete response"]),
    (8446, "6122", "What cryptographic primitive underlies the redesigned TLS 1.3 key derivation mechanism?", "The HMAC-based Extract-and-Expand Key Derivation Function (HKDF).", ["HKDF", "Extract-and-Expand"]),
    (8446, "6139", "Which two extensions are used to guide certificate selection in TLS 1.3?", "The server_name and certificate_authorities extensions.", ["server_name", "certificate_authorities"]),
    (6844, "6715", "By what transport mechanisms can CAA IODEF invalid-certificate reports be sent?", "By email with IODEF data as an attachment, a Web service (RFC 6546), or both.", ["email", "Web service"]),
    (5322, "6920", "What numeric character value range makes up a conformant Internet message?", "Characters with values in the range of 1 through 127.", ["1 through 127", "ANSI.X3-4.1986"]),
    (2045, "7120", "What does the MIME term 'entity' refer to specifically?", "It refers to the MIME-defined header fields and contents of either a message or one of the parts in the body of a multipart entity.", ["header fields and contents", "multipart entity"]),
    (879, "7168", "From what information can the directly attached network address be computed on some networks?", "From the IP address for destination hosts on the directly attached network.", ["IP address", "directly attached network"]),
    (3414, "7797", "Can data confidentiality be provided without data integrity and data origin authentication in these protocols?", "No; there is no provision for data confidentiality without both data integrity and data origin authentication.", ["no provision for data confidentiality", "data origin authentication"]),
    (4210, "7888", "What fields does a CertRepMessage data structure contain for each requested certificate?", "It contains a PKIStatusInfo field, a subject certificate, and possibly a private key.", ["PKIStatusInfo", "subject certificate"]),
    (9052, "9225", "What label types are valid in a CBOR map defined by COSE, and what must applications never create?", "Labels must be text strings or integers; applications MUST NOT create messages with incorrect labels.", ["text string", "MUST NOT create messages with incorrect labels"]),
    (2821, "377", "What two types of information are used to rank host addresses in SMTP routing?", "Multiple MX records and multihomed hosts.", ["multiple MX records", "multihomed hosts"]),
    (2821, "381", "What capability do mail-sending clients paired with POP3 or IMAP often lack under SMTP?", "They often have limited capability to queue messages for subsequent delivery attempts.", ["queue messages", "POP3 or IMAP"]),
    (793, "572", "How is the term 'packet' used generically in the TCP specification?", "To mean the data of one transaction between a host and its network.", ["one transaction", "host and its network"]),
    (793, "574", "When must a TCP sender transmit a small segment even before the window is large enough?", "When the user signals a push function.", ["push function", "small segment"]),
    (2821, "673", "When does an SMTP server identify itself to the SMTP client?", "In the connection greeting reply and in the response to the EHLO/HELO command.", ["connection greeting reply"]),
    (793, "700", "Why must the TCP retransmission timeout be determined dynamically?", "Because of the variability of the networks that compose an internetwork system and the wide range of uses of TCP connections.", ["dynamically determined", "variability of the networks"]),
    (4601, "1109", "How should data-triggered PIM-Assert messages be rate-limited?", "They should be rate-limited in an implementation-dependent manner.", ["rate-limited", "implementation-dependent"]),
    (4601, "1116", "From which PIM Hello option is per-neighbor information obtained in addition to DR Election data?", "From the LAN Prune Delay Hello option.", ["LAN Prune Delay"]),
    (4601, "1129", "What state does a router optimistically transition to when an (S,G) data packet arrives on a downstream interface with CouldAssert(S,G,I)==TRUE?", "It transitions to the 'I am Assert Winner' state and performs Actions A1.", ["I am Assert Winner", "Actions A1"]),
    (3261, "1472", "What character set is used for words of *TEXT-UTF8 in SIP descriptive fields?", "Characters from the UTF-8 charset (RFC 2279).", ["UTF-8", "RFC 2279"]),
    (3473, "2159", "What security mechanism can be used when RSVP sends end-to-end non-hop-by-hop Notify messages?", "Standard IPSEC-based integrity and authentication can be used.", ["IPSEC", "Notify"]),
    (7540, "5031", "Which frame must immediately follow the HTTP/2 client connection preface string?", "A SETTINGS frame, which MAY be empty.", ["SETTINGS frame", "MAY be empty"]),
    (4566, "5183", "What fields appear in the SDP a=rtpmap attribute syntax?", "Payload type, encoding name, clock rate, and optional encoding parameters.", ["payload type", "clock rate"]),
    (6265, "5518", "Which characters are excluded from cookie-octet values in the Set-Cookie grammar?", "CTLs, whitespace, DQUOTE, comma, semicolon, and backslash.", ["CTLs", "backslash"]),
    (8415, "6159", "Why were temporary IPv6 addresses originally introduced in stateless address autoconfiguration?", "To avoid privacy concerns from basing 64 bits of the address on EUI-64.", ["privacy concerns", "EUI-64"]),
    (3501, "6160", "Where must the CHARSET argument used in the IMAP SEARCH command be registered?", "It must be registered with IANA.", ["CHARSET", "IANA"]),
    (5246, "6244", "In TLS versions prior to 1.1, what was used as the Initialization Vector (IV) for CBC mode?", "The last ciphertext block of the previous record (the CBC residue).", ["CBC residue", "previous record"]),
    (2821, "379", "Which messages should be sent with a non-null reverse-path in SMTP?", "All messages not required by a standards-track RFC to have a null reverse-path.", ["null reverse-path", "standards-track RFC"]),
    (2616, "652", "Under what condition does the multipart/byteranges media type determine HTTP message transfer-length?", "When the message uses multipart/byteranges and transfer-length is not otherwise specified.", ["multipart/byteranges"]),
    (2821, "674", "What does each line of a multiline EHLO response contain?", "Each line contains a keyword and, optionally, one or more parameters.", ["keyword", "multiline reply"]),
    (793, "701", "What are the two interfaces of concern in the TCP specification?", "The user/TCP interface and the TCP/lower-level interface.", ["user/TCP interface", "lower-level"]),
    (4601, "1180", "When must a router ignore assert state under the AssertWinnerMetric comparison note?", "When it will win the assert once the SPT bit is set.", ["ignore the assert state", "win the assert"]),
    (4601, "1186", "Why is combining a (*,G) Join and an (S,G,rpt) Join entry in the same PIM message redundant?", "Because the (*,G) entry already covers the information provided by the (S,G,rpt) entry.", ["redundant", "(*,G)"]),
    (4601, "1188", "Is the combination of a (*,G) Prune and an (S,G,rpt) Join generated in PIM messages?", "No; that combination is not generated.", ["not generated", "(*,G) Prune"]),
    (4601, "1189", "To how many PIM neighbors are Join/Prune messages targeted?", "Join/Prune messages are targeted to a single PIM neighbor.", ["single PIM neighbor"]),
    (4601, "1190", "For what purpose could a combination of an (S,G) Prune and an (S,G,rpt) Join be used by a router?", "To switch from receiving a particular source on the shortest-path tree.", ["switch from receiving"]),
    (4601, "1202", "What state must a router set DownstreamJPState(S,G,rpt,I) to on the discard interface when it receives an (S,G) prune alert?", "It sets DownstreamJPState(S,G,rpt,I) to PRUNE.", ["PRUNE", "discard interface"]),
    (793, "2296", "Can TCP security parameters be used in a non-secure environment?", "Yes; they may be used with values indicating unclassified data.", ["unclassified data", "non-secure environment"]),
    (9147, "8100", "How must a DTLS record be interpreted if its first byte is alert(21), handshake(22), or ack(26)?", "It MUST be interpreted as a DTLSPlaintext record.", ["DTLSPlaintext", "alert(21)"]),
    (793, "2298", "What two receiver state variables does TCP update once it takes responsibility for accepted data?", "It advances RCV.NXT over the accepted data and adjusts RCV.WND.", ["RCV.NXT", "RCV.WND"]),
]


def _clean_rfc_fulltext(txt: str) -> str:
    out = []
    for ln in txt.splitlines():
        if "\x0c" in ln:
            continue
        if re.search(r"\[Page\s+\d+\]\s*$", ln):
            continue
        if re.match(r"^RFC\s+\d+\s+.*\d{4}\s*$", ln.strip()):
            continue
        out.append(ln)
    return "\n".join(out)


def _clean_errata_snippet(s: str) -> str:
    lines = []
    for ln in (s or "").splitlines():
        if re.match(r"^\s*\^+\s*$", ln):
            continue
        ln = re.sub(r"^\s*>\s*", "", ln)
        ln = re.sub(r"(?<!\S)\|(?!\S)", " ", ln)
        lines.append(ln)
    return re.sub(r"\s+", " ", " ".join(lines)).strip()


def _extract_shifted_rfc_pair(
    rfc_clean: str,
    orig_norm: str,
    corr_norm: str,
    target_len: int = 900,
    max_len: int = 1050,
    prefer_second: bool = False,
) -> tuple[str, str] | None:
    """Uniform contiguous RFC paragraph-window extractor used identically for BOTH
    Technical (ACTIVE_CONFLICT) and Editorial (NONE) errata (zero class-specific trimming)."""
    m_start = re.search(r"(?m)^1\.\s+[A-Z]", rfc_clean)
    body = rfc_clean[m_start.start() :] if m_start else rfc_clean
    raw_paras = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n", body)]
    paras = [p for p in raw_paras if len(p) >= 15]

    hits = []
    for i, p in enumerate(paras):
        pos = p.find(orig_norm)
        if pos >= 0:
            hits.append((i, i, pos, pos + len(orig_norm), p))
    if not hits:
        for span in (2, 3):
            for i in range(len(paras) - span + 1):
                combo = " ".join(paras[i : i + span])
                pos = combo.find(orig_norm)
                if pos >= 0:
                    hits.append((i, i + span - 1, pos, pos + len(orig_norm), combo))
                    break
            if hits:
                break
    if not hits:
        return None

    lo_i, hi_i, s0, s1, base_para = hits[1] if (prefer_second and len(hits) > 1) else hits[0]

    if len(base_para) > max_len:
        half = (target_len - (s1 - s0)) // 2
        w_start = max(0, s0 - max(150, half))
        w_end = min(len(base_para), s1 + max(150, half))
        if w_start > 0:
            sp = base_para.find(" ", w_start, s0)
            if sp >= 0:
                w_start = sp + 1
        if w_end < len(base_para):
            sp = base_para.rfind(" ", s1, w_end)
            if sp > s1:
                w_end = sp
        return (
            base_para[w_start:w_end].strip(),
            (base_para[w_start:s0] + corr_norm + base_para[s1:w_end]).strip(),
        )

    para_orig = base_para
    para_corr = base_para[:s0] + corr_norm + base_para[s1:]

    # Contiguous overlapping RFC chunks (one expands backward first, the other forward first)
    p1_parts = [para_orig]
    l1 = len(para_orig)
    left, right1 = lo_i - 1, hi_i + 1
    while l1 < target_len - 80:
        if left >= 0 and l1 + len(paras[left]) + 1 <= max_len:
            p1_parts.insert(0, paras[left])
            l1 += len(paras[left]) + 1
            left -= 1
        elif right1 < len(paras) and l1 + len(paras[right1]) + 1 <= max_len:
            p1_parts.append(paras[right1])
            l1 += len(paras[right1]) + 1
            right1 += 1
        else:
            break

    p2_parts = [para_corr]
    l2 = len(para_corr)
    right, left2 = hi_i + 1, lo_i - 1
    while l2 < target_len - 80:
        if right < len(paras) and l2 + len(paras[right]) + 1 <= max_len:
            p2_parts.append(paras[right])
            l2 += len(paras[right]) + 1
            right += 1
        elif left2 >= 0 and l2 + len(paras[left2]) + 1 <= max_len:
            p2_parts.insert(0, paras[left2])
            l2 += len(paras[left2]) + 1
            left2 -= 1
        else:
            break

    return " ".join(p1_parts).strip(), " ".join(p2_parts).strip()


def _sha256(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _repair_affected_nonconflict_passage(p: dict[str, Any], rfc_cache: dict[int, str], seed_idx: int) -> bool:
    """Replace any non-conflict distractor passage carrying the old errata wrapper with a
    clean ~900-char body paragraph from the same RFC."""
    pat = re.compile(r"^(?:Technical specification note for |Specification clause for )?RFC \d+ \(")
    raw_flat = re.sub(r"\s+", " ", p.get("raw_text") or "").strip()
    if not pat.match(raw_flat):
        return False
    m = re.search(r"rfc_(\d+)", str(p.get("doc_id") or ""))
    if not m:
        return False
    rn = int(m.group(1))
    rfc_path = RFC_DIR / f"rfc{rn}.txt"
    if not rfc_path.exists():
        return False
    if rn not in rfc_cache:
        rfc_cache[rn] = _clean_rfc_fulltext(rfc_path.read_text(encoding="utf-8", errors="ignore"))
    txt = rfc_cache[rn]
    m_st = re.search(r"(?m)^1\.\s+[A-Z]", txt)
    body = txt[m_st.start() :] if m_st else txt
    paras = [re.sub(r"\s+", " ", pp).strip() for pp in re.split(r"\n\s*\n", body) if len(pp.strip()) >= 120]
    start = (seed_idx * 3) % max(1, len(paras) - 3)
    chunks = []
    tot = 0
    for pp in paras[start:]:
        if tot + len(pp) + 1 > 980 and tot >= 650:
            break
        chunks.append(pp)
        tot += len(pp) + 1
    body_clean = " ".join(chunks).strip()[:1020]
    p["raw_text"] = body_clean
    p["header_free_text"] = strip_lifecycle_headers(body_clean, Domain.IETF_RFCS)
    p["header_free_text"] = re.sub(r"\s+", " ", p["header_free_text"]).strip()
    p["provenance"]["sha256_raw"] = _sha256(body_clean)
    return True


def main() -> None:
    v13_items = [json.loads(line) for line in V13_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    errata_list = json.loads(ERRATA_PATH.read_text(encoding="utf-8"))
    errata_by_id = {str(e["errata_id"]): e for e in errata_list}
    ietf_meta = json.loads(IETF_META_PATH.read_text(encoding="utf-8"))["entries"]

    rfc_cache: dict[int, str] = {}
    rng = random.Random(202604)

    v14_items: list[dict[str, Any]] = []
    repair_log: dict[str, Any] = {
        "source": str(V13_PATH),
        "n_v13": len(v13_items),
        "dropped_items": [],
        "repaired_ietf_conflicts": [],
        "rewritten_conflict_questions": [],
        "repaired_nonconflict_distractors": [],
        "added_editorial_none_items": [],
    }

    distractor_counter = 0
    for item in v13_items:
        qid = item["query_id"]
        if qid in DROPPED_IETF_CONFLICTS:
            repair_log["dropped_items"].append({"query_id": qid, "reason": DROPPED_IETF_CONFLICTS[qid]})
            continue

        xc = json.loads(json.dumps(item))
        dom = Domain(xc["domain"])

        # 1. Repair IETF ACTIVE_CONFLICT with full RFC paragraphs + audited Task 2C Q&As
        if xc["domain"] == "ietf_rfcs" and xc["conflict_type"] == "ACTIVE_CONFLICT":
            rfc_num = None
            eid = None
            for p in xc["passages"]:
                m = re.search(r"rfc_(\d+)", p["doc_id"])
                if m:
                    rfc_num = int(m.group(1))
                m2 = re.search(r"err_(\d+)", p["doc_id"])
                if m2:
                    eid = m2.group(1)
            assert rfc_num is not None and eid is not None, f"Missing RFC/EID in {qid}"
            if rfc_num not in rfc_cache:
                rfc_cache[rfc_num] = _clean_rfc_fulltext(
                    (RFC_DIR / f"rfc{rfc_num}.txt").read_text(encoding="utf-8", errors="ignore")
                )
            er = errata_by_id[str(eid)]
            if str(eid) in EID_SNIPPET_FIXES:
                orig_n, corr_n = EID_SNIPPET_FIXES[str(eid)]
            else:
                orig_n = _clean_errata_snippet(er.get("orig_text") or "")
                corr_n = _clean_errata_snippet(er.get("correct_text") or "")
            pair = _extract_shifted_rfc_pair(
                rfc_cache[rfc_num],
                orig_n,
                corr_n,
                prefer_second=(str(eid) == "3527"),
            )
            assert pair is not None, f"Failed RFC paragraph extraction for {qid} (RFC {rfc_num} EID {eid})"
            txt_pub, txt_err = pair
            assert txt_pub != txt_err, f"Identical repaired pair for {qid}"

            old_lens = [len(p["header_free_text"]) for p in xc["passages"]]
            for p in xc["passages"]:
                if p["role"] == "conflict_a" or "_pub" in p["doc_id"]:
                    p["raw_text"] = txt_pub
                    p["header_free_text"] = re.sub(r"\s+", " ", strip_lifecycle_headers(txt_pub, Domain.IETF_RFCS)).strip()
                    p["provenance"]["sha256_raw"] = _sha256(txt_pub)
                else:
                    p["raw_text"] = txt_err
                    p["header_free_text"] = re.sub(r"\s+", " ", strip_lifecycle_headers(txt_err, Domain.IETF_RFCS)).strip()
                    p["provenance"]["sha256_raw"] = _sha256(txt_err)

            # Deterministic 50/50 order randomization
            if rng.random() < 0.5:
                xc["passages"] = [xc["passages"][1], xc["passages"][0]]

            # Apply Task 2C audited question/claim rewrite if needed
            if qid in REWRITTEN_CONFLICT_QA:
                new_q, c_a, c_b, why = REWRITTEN_CONFLICT_QA[qid]
                old_q = xc["query"]
                xc["query"] = new_q
                xc["gold_answer"] = f"Conflicting active sources: '{c_a}' vs '{c_b}'. Escalating."
                xc["conflicting_claims"] = [c_a, c_b]
                repair_log["rewritten_conflict_questions"].append(
                    {"query_id": qid, "old_query": old_q, "new_query": new_q, "reason": why}
                )

            repair_log["repaired_ietf_conflicts"].append(
                {
                    "query_id": qid,
                    "rfc": rfc_num,
                    "eid": eid,
                    "old_lens": old_lens,
                    "new_lens": [len(p["header_free_text"]) for p in xc["passages"]],
                }
            )

        else:
            # 2. Repair any affected non-conflict IETF distractor passages
            if xc["domain"] == "ietf_rfcs":
                repaired_any = False
                for p in xc["passages"]:
                    distractor_counter += 1
                    if _repair_affected_nonconflict_passage(p, rfc_cache, distractor_counter):
                        repaired_any = True
                if repaired_any:
                    repair_log["repaired_nonconflict_distractors"].append(
                        {"query_id": qid, "conflict_type": xc["conflict_type"]}
                    )

            # 3. Uniform whitespace normalization & synthetic prefix cleanup across ALL classes/domains
            for p in xc["passages"]:
                cleaned = strip_lifecycle_headers(p["header_free_text"], dom)
                p["header_free_text"] = re.sub(r"\s+", " ", cleaned).strip()

        v14_items.append(xc)

    # 4. Add curated pure-editorial IETF NONE pairs via the EXACT SAME _extract_shifted_rfc_pair()
    for idx, (rfc_num, eid, query, gold_ans, req_facts) in enumerate(CURATED_EDITORIAL_NONE, 1):
        er = errata_by_id[str(eid)]
        if rfc_num not in rfc_cache:
            rfc_cache[rfc_num] = _clean_rfc_fulltext(
                (RFC_DIR / f"rfc{rfc_num}.txt").read_text(encoding="utf-8", errors="ignore")
            )
        orig_n = _clean_errata_snippet(er.get("orig_text") or "")
        corr_n = _clean_errata_snippet(er.get("correct_text") or "")
        pair = _extract_shifted_rfc_pair(rfc_cache[rfc_num], orig_n, corr_n)
        assert pair is not None, f"Failed editorial RFC extraction for RFC {rfc_num} EID {eid}"
        txt_pub, txt_ed = pair
        hf_pub = re.sub(r"\s+", " ", strip_lifecycle_headers(txt_pub, Domain.IETF_RFCS)).strip()
        hf_ed = re.sub(r"\s+", " ", strip_lifecycle_headers(txt_ed, Domain.IETF_RFCS)).strip()
        assert hf_pub != hf_ed, f"Identical editorial pair RFC {rfc_num} EID {eid}"

        # Verify every required_fact appears verbatim (case-insensitive) in BOTH passages!
        for rf in req_facts:
            assert rf.lower() in hf_pub.lower(), f"Missing fact {rf!r} in pub for RFC {rfc_num} EID {eid}"
            assert rf.lower() in hf_ed.lower(), f"Missing fact {rf!r} in ed for RFC {rfc_num} EID {eid}"

        rec = ietf_meta.get(str(rfc_num), {})
        sec = re.sub(r"\s+", " ", str(er.get("section") or "Normative Clause")).strip()
        title = rec.get("title", f"RFC {rfc_num}")
        year = str(rec.get("year") or "")
        sub_date = str(er.get("submit_date") or "")[:10] or year
        qid = f"v14_ietf_ed_none_{idx:04d}"

        p_pub = {
            "passage_id": f"{qid}_pub",
            "doc_id": f"rfc_{rfc_num}_pub",
            "domain": "ietf_rfcs",
            "title": f"RFC {rfc_num}: {title} (Section {sec})",
            "raw_text": txt_pub,
            "header_free_text": hf_pub,
            "role": "current",
            "scope_label": None,
            "native_status": "active",
            "provenance": {
                "source_name": "IETF RFC Series (Published Specification)",
                "url": f"https://www.rfc-editor.org/rfc/rfc{rfc_num}.txt",
                "commit_sha": None,
                "license": "IETF Trust",
                "identifier": f"RFC-{rfc_num}-Sec-{sec}",
                "publication_date": year or None,
                "section": sec,
                "sha256_raw": _sha256(txt_pub),
            },
        }
        p_ed = {
            "passage_id": f"{qid}_ed",
            "doc_id": f"rfc_{rfc_num}_ed_{eid}",
            "domain": "ietf_rfcs",
            "title": f"RFC {rfc_num} Editorial Erratum EID {eid} (Section {sec})",
            "raw_text": txt_ed,
            "header_free_text": hf_ed,
            "role": "current",
            "scope_label": None,
            "native_status": "active",
            "provenance": {
                "source_name": "IETF RFC Errata Database (Editorial)",
                "url": f"https://www.rfc-editor.org/errata/eid{eid}",
                "commit_sha": None,
                "license": "IETF Trust",
                "identifier": f"RFC-{rfc_num}-EID-{eid}",
                "publication_date": sub_date or None,
                "section": sec,
                "sha256_raw": _sha256(txt_ed),
            },
        }
        passages = [p_pub, p_ed]
        if rng.random() < 0.5:
            passages = [p_ed, p_pub]

        new_item = {
            "query_id": qid,
            "domain": "ietf_rfcs",
            "split": "test",
            "group_id": f"ietf_ed_{rfc_num}_{eid}",
            "query": query,
            "conflict_type": "NONE",
            "gold_action": "ANSWER",
            "passages": passages,
            "gold_answer": gold_ans,
            "required_facts": req_facts,
            "forbidden_stale_facts": [],
            "scope_branches": {},
            "conflicting_claims": [],
            "verification": {
                "label_certification": "source_metadata_certified",
                "verifier_model": "phase2_editorial_errata_audit",
                "verifier_agreement": True,
                "header_leakage_hits": [],
                "human_audit_status": "pending",
                "notes": f"Pure editorial IETF erratum (EID {eid}) on RFC {rfc_num}; wording differs slightly with identical technical meaning.",
            },
            "metadata": {
                "none_subtype": "ietf_editorial_erratum",
                "rfc_num": rfc_num,
                "errata_id": eid,
            },
        }
        v14_items.append(new_item)
        repair_log["added_editorial_none_items"].append(
            {"query_id": qid, "rfc": rfc_num, "eid": eid, "lens": [len(passages[0]["header_free_text"]), len(passages[1]["header_free_text"])]}
        )

    # 5. Final hard invariant checks across ALL v14 items
    prefix_pat = re.compile(r"^(?:Technical specification note for |Specification clause for )?RFC \d+ \(")
    for it in v14_items:
        p0, p1 = it["passages"][0]["header_free_text"], it["passages"][1]["header_free_text"]
        if it["conflict_type"] in ("ACTIVE_CONFLICT", "SUPERSEDED", "SCOPE_DISJOINT") or it.get("metadata", {}).get("none_subtype") == "ietf_editorial_erratum":
            assert p0 != p1, f"Identical passages in {it['query_id']}"
        assert not prefix_pat.match(p0) and not prefix_pat.match(p1), f"Prefix leak in {it['query_id']}"
        assert not re.match(r"^Section\s+\d", p0) and not re.match(r"^Section\s+\d", p1), f"Section leak in {it['query_id']}"
        assert "\n" not in p0 and "\n" not in p1, f"Newline leak in {it['query_id']}"
        assert audit_header_leakage(p0) == [], f"Header leak in {it['query_id']} p0"
        assert audit_header_leakage(p1) == [], f"Header leak in {it['query_id']} p1"

    V14_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    v14_jsonl_path = V14_RESULTS_DIR / "v14_full.jsonl"
    serialized = "\n".join(json.dumps(x, ensure_ascii=False) for x in v14_items) + "\n"
    v14_jsonl_path.write_text(serialized, encoding="utf-8")
    V14_DATA_PATH.write_text(serialized, encoding="utf-8")

    # Summary stats
    repair_log["n_v14"] = len(v14_items)
    repair_log["by_domain"] = dict(Counter(x["domain"] for x in v14_items))
    repair_log["by_class"] = dict(Counter(x["conflict_type"] for x in v14_items))
    ietf_v14 = [x for x in v14_items if x["domain"] == "ietf_rfcs"]
    repair_log["ietf_by_class"] = dict(Counter(x["conflict_type"] for x in ietf_v14))
    repair_log["ietf_median_len_by_class"] = {
        ct: int(statistics.median(len(p["header_free_text"]) for x in ietf_v14 if x["conflict_type"] == ct for p in x["passages"]))
        for ct in sorted({x["conflict_type"] for x in ietf_v14})
    }

    (V14_RESULTS_DIR / "v14_repair_log.json").write_text(json.dumps(repair_log, indent=2), encoding="utf-8")

    # Run automated giveaway checker (Task 2D)
    giveaway_rep = evaluate_giveaways(v14_jsonl_path)
    (V14_RESULTS_DIR / "v14_giveaway_report.json").write_text(json.dumps(giveaway_rep, indent=2), encoding="utf-8")

    print(f"Built RealConflict-v1.4: n={len(v14_items)} (from v1.3 n={len(v13_items)}, dropped={len(repair_log['dropped_items'])}, added_editorial_none={len(repair_log['added_editorial_none_items'])})")
    print("By class :", repair_log["by_class"])
    print("By domain:", repair_log["by_domain"])
    print("IETF by class:", repair_log["ietf_by_class"])
    print("IETF median passage length by class:", repair_log["ietf_median_len_by_class"])
    print("\n=== GIVEAWAY CHECK SUMMARY ===")
    for dom, d in giveaway_rep["domains"].items():
        print(
            f"  [{dom}] pos={d['n_pos']} neg={d['n_neg']} reliable={d['reliable']} "
            f"fmt={d['start_end_formatting']['max']:.4f} "
            f"len={d['passage_length']['max']:.4f} "
            f"ovl={d['word_overlap']['max']:.4f} -> {'PASS' if d['pass'] else 'FAIL'}"
        )
    print(f"OVERALL (all reliable domains <= 0.65): {'PASS' if giveaway_rep['all_reliable_pass'] else 'FAIL'}")


if __name__ == "__main__":
    main()
