// Private bootstrap for the two independent maps. Never CDN-cache user data.
const INITIAL_URL='https://decode-journal.romainfalanga83.workers.dev/api/initial-state?page=';
const safeJSON=value=>JSON.stringify(value).replace(/[<>&\u2028\u2029]/g,c=>'\\u'+c.charCodeAt(0).toString(16).padStart(4,'0'));

function anonymousState(page) {
  return {page,responses:{'/api/me':{status:200,body:{user:null}}}};
}

async function memberState(page,key,sessionCookie) {
  const controller=new AbortController();
  let timer;
  const deadline=new Promise(resolve=>{timer=setTimeout(()=>{controller.abort();resolve(null)},300)});
  const headers=new Headers({Cookie:sessionCookie});
  const initial=Promise.resolve().then(()=>fetch(INITIAL_URL+key,{method:'GET',headers,cache:'no-store',redirect:'error',signal:controller.signal}))
    .then(async response=>{
      if(!response.ok)return null;
      const value=await response.json();
      const me=value?.responses?.['/api/me'];
      if(value?.page!==page||!Number.isInteger(me?.status))return null;
      if(me.status>=400&&me.status<=599)return {page,responses:{'/api/me':{status:me.status,body:{}}}};
      if(me.status!==200)return null;
      if(me.body?.user===null)return anonymousState(page);
      if(typeof me.body?.user?.id!=='string'||!me.body.user.id)return null;
      // Also minimize responses from an older Worker during a rolling deployment.
      const responses={'/api/me':{status:200,body:{user:{id:me.body.user.id}}}};
      const mapPath='/api/'+key;
      if(value.responses[mapPath])responses[mapPath]=value.responses[mapPath];
      return {page,responses};
    }).catch(()=>null);
  try{return await Promise.race([initial,deadline]);}
  finally{clearTimeout(timer);}
}

export default async function personalPageData(request,context) {
  const path=new URL(request.url).pathname;
  if(request.method!=='GET'||!['/cartographie','/cartographie/','/mes-symptomes','/mes-symptomes/'].includes(path))return;
  const symptoms=path.startsWith('/mes-symptomes'),page=symptoms?'/mes-symptomes/':'/cartographie/';
  const sessionCookie=(request.headers.get('cookie')||'').split(';').map(value=>value.trim()).find(value=>value.startsWith('__Host-dte_session='));
  const initial=sessionCookie?memberState(page,symptoms?'symptomes':'cartographie',sessionCookie):anonymousState(page);
  const [response,data]=await Promise.all([context.next(),initial]);
  const outHeaders=new Headers(response.headers);
  for(const name of ['Cache-Control','CDN-Cache-Control','Netlify-CDN-Cache-Control'])outHeaders.set(name,'private, no-store');
  const vary=outHeaders.get('Vary');
  if(!vary?.split(',').some(value=>['cookie','*'].includes(value.trim().toLowerCase())))outHeaders.set('Vary',vary?vary+', Cookie':'Cookie');
  for(const name of ['ETag','Last-Modified','Content-Length'])outHeaders.delete(name);
  let body=response.body;
  if(data&&response.ok&&(outHeaders.get('Content-Type')||'').toLowerCase().startsWith('text/html')){
    const html=await response.text();
    body=html.replace(/<\/head\s*>/i,()=>'<script id="cartographie-initial" type="application/json">'+safeJSON(data)+'</script></head>');
    outHeaders.delete('Content-Encoding');
  }
  // Failed preload leaves the ordinary page intact; the browser can retry its APIs.
  return new Response(body,{status:response.status,statusText:response.statusText,headers:outHeaders});
}
