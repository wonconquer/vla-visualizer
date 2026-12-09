"""Presentation shared by the learning pages; all controls remain native Streamlit widgets."""

import streamlit as st


def masthead():
    st.html("""
    <style>
    :root{--vla-ink:#183a36;--vla-teal:#125e55;--vla-soft:#eeefe6;
          --vla-paper:#fbfaf5;--vla-line:#d3dbcf;--vla-rust:#974827}
    [data-testid="stMainBlockContainer"]{max-width:1380px;padding-top:4.45rem;padding-bottom:4rem}
    .vla-mast{display:flex;gap:.6rem;align-items:center;font:700 1.15rem/1.25 system-ui,sans-serif;
              color:var(--vla-ink);letter-spacing:-.04em}
    .vla-mark{width:1.45rem;height:1.45rem;position:relative;display:inline-block;
              border:2px solid var(--vla-teal);border-radius:3px}
    .vla-mark:after{content:"";position:absolute;width:.7rem;height:.7rem;right:-.25rem;
                    bottom:-.2rem;background:var(--vla-rust);border:2px solid var(--vla-paper)}
    [data-testid="stMain"] h1,[data-testid="stMain"] h2{color:var(--vla-ink);letter-spacing:-.035em}
    [data-testid="stMain"] h1{font-family:Georgia,serif;font-weight:500;line-height:1.08}
    [data-testid="stMain"] h2{font-weight:650}
    [data-testid="stMain"] [data-testid="stMetric"]{background:#eff3eb;padding:.75rem 1rem;
                        border:1px solid var(--vla-line);border-radius:.6rem}
    [data-testid="stMain"] [data-testid="stExpander"] details{border-color:var(--vla-line)}
    .st-key-_learning_page [role="radiogroup"]{display:flex;flex-wrap:wrap;gap:.15rem .35rem;
                          border-bottom:1px solid var(--vla-line);padding:0 0 .28rem}
    .st-key-_learning_page [role="radiogroup"] label{margin:0;padding:.52rem .9rem;
                       min-height:2.5rem;border-radius:.35rem .35rem 0 0;
                       color:var(--vla-ink);border-bottom:3px solid transparent;cursor:pointer}
    .st-key-_learning_page [role="radiogroup"] label > div:first-child{position:absolute;
                              clip-path:inset(50%);width:1px;height:1px;overflow:hidden}
    .st-key-_learning_page [role="radiogroup"] label > div:last-child{padding:0}
    .st-key-_learning_page label p{font-size:.94rem;line-height:1.25}
    .st-key-_learning_page label:hover{background:var(--vla-soft)}
    .st-key-_learning_page label:has(input:checked){background:#e2eee6;color:#154f46;
                                                    border-bottom-color:var(--vla-teal)}
    .st-key-_learning_page label:has(input:checked) p{font-weight:650}
    .st-key-_learning_page label:has(input:focus-visible){outline:3px solid var(--vla-rust);
                                                          outline-offset:-2px}
    .st-key-overview_hero{border-bottom:1px solid var(--vla-line);padding:1rem 0 1.5rem}
    .st-key-overview_hero h1{font-size:clamp(2.6rem,4.5vw,4.8rem);max-width:15ch;
                             padding:0 0 .1rem}
    .st-key-overview_hero [data-testid="stButton"] button{padding:.42rem 1.15rem}
    .st-key-overview_observation{background:#edf2e9;border:1px solid var(--vla-line);
                               border-radius:.85rem;padding:.75rem 1rem}
    :is(.st-key-overview_observation,.st-key-beginner_cameras)
      :is([data-testid="stElementContainer"],[data-testid="stFullScreenFrame"],
          [data-testid="stFullScreenFrame"] > div,[data-testid="stImage"],
          [data-testid="stImageContainer"]):has(img){width:100%;max-width:100%}
    .st-key-overview_observation [data-testid="stImage"] img{display:block;max-height:17.5rem;
                        object-fit:contain;background:#172923;border-radius:.45rem;width:100%}
    .st-key-beginner_cameras [data-testid="stImage"] img{max-height:16rem;object-fit:contain;
                       width:100%;background:#172923;border-radius:.45rem}
    .vla-quote{border-left:3px solid var(--vla-rust);padding:.2rem 0 .2rem .9rem;
               margin:.2rem 0 .4rem;color:var(--vla-ink);font:italic 1.35rem/1.4 Georgia,serif}
    .vla-path{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:1rem}
    .vla-path section{background:#f0f2e9;border-top:3px solid var(--vla-teal);
                     border-radius:0 0 .5rem .5rem;padding:.85rem 1rem}
    .vla-path section:nth-child(2){border-color:#667a42}
    .vla-path section:nth-child(3){border-color:var(--vla-rust)}
    .vla-path h3{font:650 1.05rem/1.4 system-ui,sans-serif;margin:0 0 .3rem;padding:0}
    .vla-path p{margin:0}
    .st-key-level_routes button{min-height:7.5rem;align-items:flex-start;justify-content:flex-start;
                     background:#f0f2e9;border:1px solid var(--vla-line);
                     border-top:3px solid var(--vla-teal);border-radius:0 0 .5rem .5rem;
                     padding:.8rem 1rem;text-align:left;color:var(--vla-ink)}
    .st-key-level_routes button p{font-size:.95rem;line-height:1.45}
    .st-key-level_routes button strong{font-size:1.1rem;color:var(--vla-teal)}
    .st-key-route_Intermediate button{border-top-color:#667a42}
    .st-key-route_Advanced button{border-top-color:var(--vla-rust)}
    .st-key-level_routes button:hover{background:#e1ebde;border-color:var(--vla-teal)}
    .st-key-level_routes button:focus-visible{outline:3px solid var(--vla-rust);outline-offset:2px}
    @media (min-width:850px){
      [data-testid="stMain"]{scroll-padding-top:7.5rem}
      [data-testid="stElementContainer"].st-key-_learning_page{
        position:sticky;top:3.75rem;z-index:10;width:100%;align-self:stretch;
        background:var(--vla-paper)}
    }
    @media (max-width:700px){
      [data-testid="stMainBlockContainer"]{padding:4.25rem 1rem 2rem}
      .st-key-_learning_page [role="radiogroup"]{gap:.1rem}
      .st-key-_learning_page [role="radiogroup"] label{padding:.45rem .58rem}
      .st-key-overview_hero{padding-top:.2rem}
      .st-key-level_routes button{min-height:auto}
      .vla-path{grid-template-columns:1fr;gap:.55rem}
    }
    </style>
    <div class="vla-mast"><span class="vla-mark" aria-hidden="true"></span>VLA Explorer</div>
    """)
